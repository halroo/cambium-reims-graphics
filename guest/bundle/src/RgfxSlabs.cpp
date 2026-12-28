/*
 * RgfxSlabs: 4 KiB sub-allocator for small Shared buffers over direct in-process
 * M2vApi Shared placement heaps (RgfxSlabs.hpp).
 */

#include "RgfxSlabs.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iterator>

#if defined(__APPLE__)
#include <pthread.h>
#endif

#include "RgfxSerializer.hpp"

namespace {
uint64_t roundUp(uint64_t value, uint64_t unit)
{
	return (value + unit - 1) & ~(unit - 1);
}

uint64_t powerOfTwoAtLeast(uint64_t value)
{
	uint64_t p = 1;
	while (p < value)
		p <<= 1;
	return p;
}

constexpr uint32_t kStorageShift = 4;
constexpr uint32_t kStorageMask = 0xf0;
constexpr uint32_t kStorageShared = 0;
constexpr int32_t kHeapTypePlacement = 1;
} // namespace

// --- RgfxDirectSlabSource ----------------------------------------------------

RgfxDirectSlabSource::RgfxDirectSlabSource(RgfxSerializer &serializer, uint64_t capacity)
    : m_serializer(serializer), m_capacity(capacity)
{
}

bool RgfxDirectSlabSource::heaped(uint32_t options) const
{
	const uint32_t storage = (options & kStorageMask) >> kStorageShift;
	return storage == kStorageShared;
}

bool RgfxDirectSlabSource::serves(uint32_t options, uint64_t size, bool dedicated) const
{
	return heaped(options) && !dedicated && size > 0 && size % kUnit == 0 && size <= slabMax();
}

bool RgfxDirectSlabSource::take(uint64_t size, bool heap, Memory *out)
{
	if (!heap || size == 0 || size % kUnit != 0)
		return false;
	out->bytes = nullptr;
	out->size = size;
	out->zeroed = true;
	out->gpuAddress = 0;
	return true;
}

void RgfxDirectSlabSource::give(const Memory &) {}

bool RgfxDirectSlabSource::makeHeap(Memory &memory, uint32_t options, Heap *out)
{
	RgfxCreated created = m_serializer.createHeap(memory.size, options, kHeapTypePlacement);
	if (created.obj_id == 0 || created.contents == nullptr || m_serializer.refused(created))
		return false;
	memory.bytes = static_cast<uint8_t *>(created.contents);
	memory.gpuAddress = created.gpu_address;
	out->objId = created.obj_id;
	out->gpuAddress = created.gpu_address;
	out->ownsAddress = false;
	return true;
}

void RgfxDirectSlabSource::dropHeap(const Heap &heap)
{
	if (heap.objId != 0)
		m_serializer.destroy(heap.objId);
}

bool RgfxDirectSlabSource::makeBuffer(const Memory &, const Heap &heap, uint64_t offset,
                                      uint64_t length, uint32_t options, Made *out)
{
	if (heap.objId == 0)
		return false;
	RgfxCreated created = m_serializer.createBufferAtOffset(heap.objId, offset, length, options);
	if (m_serializer.refused(created))
		return false;
	out->objId = created.obj_id;
	out->gpuAddress = created.gpu_address;
	out->ownsAddress = false;
	return true;
}

// --- runs --------------------------------------------------------------------

void RgfxSlabs::Runs::add(uint64_t at, uint64_t length)
{
	if (length == 0)
		return;
	bytes += length;
	uint64_t start = at, end = at + length;
	auto after = runs.lower_bound(at);
	if (after != runs.begin()) {
		auto before = std::prev(after);
		if (before->first + before->second == start) {
			start = before->first;
			runs.erase(before);
		}
	}
	if (after != runs.end() && after->first == end) {
		end += after->second;
		runs.erase(after);
	}
	runs[start] = end - start;
}

bool RgfxSlabs::Runs::takeFirstFit(uint64_t length, uint64_t *at)
{
	if (length > bytes)
		return false;
	for (auto it = runs.begin(); it != runs.end(); ++it) {
		if (it->second < length)
			continue;
		const uint64_t start = it->first, rest = it->second - length;
		runs.erase(it);
		if (rest != 0)
			runs[start + length] = rest;
		bytes -= length;
		*at = start;
		return true;
	}
	return false;
}

bool RgfxSlabs::Runs::takeAt(uint64_t at, uint64_t length)
{
	auto it = runs.upper_bound(at);
	if (it == runs.begin())
		return false;
	--it;
	const uint64_t start = it->first, end = it->first + it->second;
	if (at + length > end)
		return false;
	runs.erase(it);
	if (start < at)
		runs[start] = at - start;
	if (at + length < end)
		runs[at + length] = end - (at + length);
	bytes -= length;
	return true;
}

void RgfxSlabs::Runs::cut(uint64_t at, uint64_t length,
                          std::vector<std::pair<uint64_t, uint64_t>> *out)
{
	const uint64_t end = at + length;
	auto it = runs.upper_bound(at);
	if (it != runs.begin() && std::prev(it)->first + std::prev(it)->second > at)
		--it;
	while (it != runs.end() && it->first < end) {
		const uint64_t start = it->first, stop = it->first + it->second;
		it = runs.erase(it);
		if (start < at)
			runs[start] = at - start;
		if (stop > end)
			runs[end] = stop - end;
		const uint64_t from = std::max(start, at), to = std::min(stop, end);
		bytes -= to - from;
		if (out != nullptr)
			out->emplace_back(from, to - from);
	}
}

// --- the allocator -----------------------------------------------------------

RgfxSlabs::RgfxSlabs(RgfxSlabSource &source) : m_source(source) {}

void RgfxSlabs::setFirst(RgfxSlabSource *first)
{
	std::lock_guard<std::mutex> hold(m_lock);
	m_first = first;
}

RgfxSlabs::~RgfxSlabs()
{
	{
		std::lock_guard<std::mutex> hold(m_lock);
		m_stop = true;
	}
	m_wake.notify_all();
	if (m_thread.joinable())
		m_thread.join();
	for (Slab *slab : m_all)
		delete slab;
}

bool RgfxSlabs::start()
{
	std::lock_guard<std::mutex> hold(m_lock);
	if (m_running)
		return true;
	try {
		m_thread = std::thread(&RgfxSlabs::run, this);
	} catch (...) {
		return false;
	}
	m_running = true;
	return true;
}

void RgfxSlabs::setClock(Clock now, void *context)
{
	std::lock_guard<std::mutex> hold(m_lock);
	m_clock = now;
	m_clockContext = context;
}

uint64_t RgfxSlabs::nowMs() const
{
	if (m_clock != nullptr)
		return m_clock(m_clockContext);
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

RgfxSlabs::Class &RgfxSlabs::classOf(uint32_t options)
{
	return m_classes[options];
}

RgfxSlabs::Slab *RgfxSlabs::makeSlab(RgfxSlabSource &source, uint64_t size, uint32_t options,
                                     bool dedicated, bool *refused)
{
	RgfxSlabSource::Memory memory;
	const bool heaped = source.heapedSlab(size, options, dedicated);
	if (!source.take(size, heaped, &memory))
		return nullptr;
	RgfxSlabSource::Heap heap;
	if (heaped && !source.makeHeap(memory, options, &heap)) {
		source.give(memory);
		*refused = true;
		return nullptr;
	}
	Slab *slab = new Slab;
	slab->source = &source;
	slab->memory = memory;
	slab->heap = heap;
	slab->options = options;
	slab->dedicated = dedicated;
	slab->free.add(0, memory.size);
	if (!memory.zeroed)
		slab->dirty.add(0, memory.size);
	return slab;
}

bool RgfxSlabs::takeIn(Slab *slab, uint64_t size, uint64_t keep,
                       std::vector<std::pair<uint64_t, uint64_t>> *zero, uint64_t *at)
{
	if (slab->dedicated) {
		if (!slab->free.takeAt(0, size))
			return false;
		*at = 0;
	} else if (!slab->free.takeFirstFit(size, at)) {
		return false;
	}
	slab->used += size;
	std::vector<std::pair<uint64_t, uint64_t>> dirty;
	slab->dirty.cut(*at, size, &dirty);
	for (const auto &piece : dirty) {
		const uint64_t from = std::max(piece.first, *at + keep);
		const uint64_t to = piece.first + piece.second;
		if (from < to)
			zero->emplace_back(from, to - from);
	}
	if (slab->dirty.bytes == 0)
		m_dirtySlabs.erase(slab);
	return true;
}

bool RgfxSlabs::take(uint64_t length, uint32_t options, uint64_t keep, Range *out)
{
	options = m_source.classOptions(options);
	RgfxSlabSource *first = nullptr;
	{
		std::lock_guard<std::mutex> hold(m_lock);
		first = m_first;
	}
	const uint64_t widest = std::max(m_source.unit(), first != nullptr ? first->unit() : 0);
	if (length == 0 || length > UINT64_MAX - widest)
		return false;
	const uint64_t size = roundUp(length, kGranule);
	keep = std::min(keep, size);
	const RgfxSlabSource &leading = first != nullptr ? *first : m_source;
	const uint64_t smallMax = std::max(kSmallMax, leading.smallMax());
	const uint64_t slabMax = std::max(kSlabMax, leading.slabMax());
	const bool dedicated = size > smallMax;
	const uint64_t unit = m_source.unit();
	std::vector<std::pair<uint64_t, uint64_t>> zero;
	Slab *in = nullptr;
	uint64_t at = 0;
	uint64_t want = 0;
	bool wake = false;
	{
		std::lock_guard<std::mutex> hold(m_lock);
		if (dedicated) {
			Slab *best = nullptr;
			for (Slab *slab : m_cached) {
				const uint64_t need = roundUp(size, slab->source->unit());
				if (slab->options == options && slab->zeroing == 0 && slab->memory.size >= need &&
				    slab->memory.size / 2 <= need &&
				    (best == nullptr || slab->memory.size < best->memory.size))
					best = slab;
			}
			if (best != nullptr && takeIn(best, size, keep, &zero, &at)) {
				uncache(best);
				in = best;
				wake = best->dirty.bytes != 0;
				m_churn.dedicatedReused++;
				m_churn.dedicatedReusedBytes += best->memory.size;
				wake = churned() || wake;
			}
		} else {
			Class &cls = classOf(options);
			for (Slab *slab : cls.open) {
				const bool wasEmpty = slab->used == 0;
				if (slab->free.bytes >= size && takeIn(slab, size, keep, &zero, &at)) {
					if (wasEmpty) {
						cls.empty--;
						m_churn.refilled++;
						m_churn.refilledBytes += slab->memory.size;
						wake = churned() || wake;
					}
					if (slab->free.bytes == 0)
						cls.open.erase(slab);
					in = slab;
					break;
				}
			}
			if (in == nullptr) {
				want = std::max(cls.nextSize, powerOfTwoAtLeast(2 * size));
				want = std::max(std::min(want, slabMax), roundUp(size, unit));
				want = roundUp(want, unit);
			}
		}
	}
	if (in == nullptr) {
		const uint64_t least = roundUp(size, unit);
		uint64_t ask = dedicated ? least : std::max(std::min(want, m_source.slabMax()), least);
		bool refused = false;
		auto fromOwn = [&]() -> Slab * {
			if (!m_source.serves(options, ask, dedicated)) {
				refused = true;
				return nullptr;
			}
			return makeSlab(m_source, ask, options, dedicated, &refused);
		};
		auto fromEither = [&]() -> Slab * {
			const uint64_t firstSize =
			    first != nullptr ? roundUp(dedicated ? size : want, first->unit()) : 0;
			if (first != nullptr && first->serves(options, firstSize, dedicated)) {
				bool firstRefused = false;
				Slab *slab = makeSlab(*first, firstSize, options, dedicated, &firstRefused);
				if (slab != nullptr)
					return slab;
			}
			return fromOwn();
		};
		Slab *made = fromEither();
		for (bool firstRound = true; made == nullptr && !refused; firstRound = false) {
			if (!reclaim() && !firstRound)
				break;
			made = fromEither();
		}
		bool halved = false;
		while (made == nullptr && !refused && !dedicated && ask > least) {
			ask = std::max(roundUp(ask / 2, unit), least);
			halved = true;
			made = fromOwn();
		}
		if (made == nullptr)
			return false;
		std::lock_guard<std::mutex> hold(m_lock);
		made->serial = m_nextSerial++;
		m_all.insert(made);
		takeIn(made, size, keep, &zero, &at);
		if (made->dirty.bytes != 0) {
			m_dirtySlabs.insert(made);
			wake = true;
		}
		if (dedicated) {
			m_churn.dedicatedMade++;
		} else {
			m_churn.classMade++;
			m_churn.classMadeBytes += made->memory.size;
		}
		wake = churned() || wake;
		if (!dedicated) {
			Class &cls = classOf(options);
			cls.slabs.push_back(made);
			if (made->free.bytes != 0)
				cls.open.insert(made);
			if (!halved)
				cls.nextSize = std::min(want * 2, slabMax);
		}
		in = made;
	}
	if (wake)
		m_wake.notify_one();
	for (const auto &piece : zero)
		std::memset(in->memory.bytes + piece.first, 0, piece.second);
	out->slab = in;
	out->offset = at;
	out->size = size;
	out->contents = in->memory.bytes + at;
	out->zeroFrom = keep;
	return true;
}

bool RgfxSlabs::makeBuffer(const Range &range, uint64_t length, uint32_t options,
                           RgfxSlabSource::Made *out)
{
	Slab *slab = const_cast<Slab *>(static_cast<const Slab *>(range.slab));
	RgfxSlabSource &source = *slab->source;
	if (!source.overCopy(options))
		return source.makeBuffer(slab->memory, slab->heap, range.offset, length, options, out);
	RgfxSlabSource::Made copy;
	if (!source.makeBuffer(slab->memory, slab->heap, range.offset, length, slab->options, &copy))
		return false;
	const bool made = source.makeOverCopy(copy, length, options, range.zeroFrom, out);
	std::lock_guard<std::mutex> hold(m_lock);
	slab->copies[range.offset] = copy;
	return made;
}

void RgfxSlabs::uncache(Slab *slab)
{
	auto it = std::find(m_cached.begin(), m_cached.end(), slab);
	if (it == m_cached.end())
		return;
	m_cached.erase(it);
	m_cachedBytes -= slab->memory.size;
}

void RgfxSlabs::doom(Slab *slab)
{
	if (slab->doomed)
		return;
	slab->doomed = true;
	if (slab->dedicated) {
		uncache(slab);
	} else {
		Class &cls = classOf(slab->options);
		cls.open.erase(slab);
		auto it = std::find(cls.slabs.begin(), cls.slabs.end(), slab);
		if (it != cls.slabs.end())
			cls.slabs.erase(it);
		if (cls.slabs.empty())
			cls.nextSize = kSlabFirst;
		if (slab->used == 0) {
			if (cls.empty > 0)
				cls.empty--;
			m_churn.emptyLetGo++;
			churned();
		}
	}
	m_dirtySlabs.erase(slab);
	m_doomed.push_back(slab);
}

void RgfxSlabs::give(const Range &range)
{
	Slab *slab = const_cast<Slab *>(static_cast<const Slab *>(range.slab));
	RgfxSlabSource::Made copy;
	{
		std::lock_guard<std::mutex> hold(m_lock);
		auto it = slab->copies.find(range.offset);
		if (it != slab->copies.end()) {
			copy = it->second;
			slab->copies.erase(it);
		}
	}
	if (copy.objId == 0) {
		giveBack(range);
		return;
	}
	slab->source->dropCopy(copy, [this, range] { giveBack(range); });
}

void RgfxSlabs::giveBack(const Range &range)
{
	Slab *slab = const_cast<Slab *>(static_cast<const Slab *>(range.slab));
	bool dropNow = false;
	{
		std::lock_guard<std::mutex> hold(m_lock);
		slab->free.add(range.offset, range.size);
		slab->dirty.add(range.offset, range.size);
		slab->used -= range.size;
		m_dirtySlabs.insert(slab);
		if (slab->dedicated) {
			slab->idleSince = nowMs();
			m_cached.push_back(slab);
			m_cachedBytes += slab->memory.size;
			const RgfxSlabSource *source = slab->source;
			const uint64_t cap = source->capacity() / 16;
			while (cachedBytesOf(source) > cap)
				doom(*std::find_if(m_cached.begin(), m_cached.end(),
				                   [source](const Slab *s) { return s->source == source; }));
		} else {
			Class &cls = classOf(slab->options);
			cls.open.insert(slab);
			if (slab->used == 0) {
				m_churn.emptied++;
				churned();
			}
			if (slab->used == 0 && ++cls.empty > kEmptyKept) {
				doom(slab);
			} else if (slab->used == 0) {
				slab->idleSince = nowMs();
				const uint64_t due = slab->idleSince + kCacheIdleMs;
				if (m_emptyDue == 0 || due < m_emptyDue)
					m_emptyDue = due;
			}
		}
		dropNow = !m_running && !m_doomed.empty();
	}
	m_wake.notify_one();
	if (dropNow)
		dropDoomed(false);
}

void RgfxSlabs::drop(Slab *slab)
{
	const uint64_t serial = slab->serial;
	if (slab->heap.objId != 0)
		slab->source->dropHeap(slab->heap);
	slab->source->give(slab->memory);
	delete slab;
	{
		std::lock_guard<std::mutex> hold(m_lock);
		m_dropping.erase(serial);
	}
	m_dropped.notify_all();
}

bool RgfxSlabs::waitForDrops()
{
	std::unique_lock<std::mutex> hold(m_lock);
	std::set<uint64_t> waited = m_dropping;
	for (const Slab *slab : m_doomed)
		waited.insert(slab->serial);
	m_dropped.wait(hold, [&] {
		for (uint64_t serial : waited) {
			if (m_dropping.count(serial) != 0)
				return false;
		}
		for (const Slab *slab : m_doomed) {
			if (waited.count(slab->serial) != 0)
				return false;
		}
		return true;
	});
	return !waited.empty();
}

uint64_t RgfxSlabs::cachedBytesOf(const RgfxSlabSource *source) const
{
	uint64_t bytes = 0;
	for (const Slab *slab : m_cached) {
		if (slab->source == source)
			bytes += slab->memory.size;
	}
	return bytes;
}

bool RgfxSlabs::reclaim()
{
	const bool dropped = dropDoomed(true) != 0;
	const bool waited = waitForDrops();
	return dropped || waited;
}

size_t RgfxSlabs::dropDoomed(bool evict)
{
	std::vector<Slab *> drops;
	{
		std::lock_guard<std::mutex> hold(m_lock);
		if (evict) {
			while (!m_cached.empty())
				doom(m_cached.front());
			for (auto &entry : m_classes) {
				std::vector<Slab *> empty;
				for (Slab *slab : entry.second.slabs) {
					if (slab->used == 0)
						empty.push_back(slab);
				}
				for (Slab *slab : empty)
					doom(slab);
			}
		}
		for (auto it = m_doomed.begin(); it != m_doomed.end();) {
			if ((*it)->zeroing == 0) {
				drops.push_back(*it);
				m_dropping.insert((*it)->serial);
				m_all.erase(*it);
				it = m_doomed.erase(it);
			} else {
				++it;
			}
		}
	}
	for (Slab *slab : drops)
		drop(slab);
	return drops.size();
}

bool RgfxSlabs::step()
{
	logChurn();
	Slab *drops = nullptr;
	Slab *zeroIn = nullptr;
	uint64_t at = 0, length = 0;
	{
		std::lock_guard<std::mutex> hold(m_lock);
		const uint64_t now = nowMs();
		while (!m_cached.empty() && now - m_cached.front()->idleSince >= kCacheIdleMs)
			doom(m_cached.front());
		if (m_emptyDue != 0 && now >= m_emptyDue)
			decayEmpty(now);
		for (auto it = m_doomed.begin(); it != m_doomed.end(); ++it) {
			if ((*it)->zeroing == 0) {
				drops = *it;
				m_dropping.insert(drops->serial);
				m_all.erase(drops);
				m_doomed.erase(it);
				break;
			}
		}
		if (drops == nullptr) {
			while (!m_dirtySlabs.empty()) {
				Slab *slab = *m_dirtySlabs.begin();
				if (slab->dirty.bytes == 0) {
					m_dirtySlabs.erase(slab);
					continue;
				}
				auto first = slab->dirty.runs.begin();
				at = first->first;
				length = std::min(first->second, kZeroPiece);
				slab->dirty.cut(at, length, nullptr);
				if (slab->dirty.bytes == 0)
					m_dirtySlabs.erase(slab);
				if (!slab->free.takeAt(at, length))
					continue;
				slab->zeroing++;
				zeroIn = slab;
				break;
			}
		}
	}
	if (drops != nullptr) {
		drop(drops);
		return true;
	}
	if (zeroIn == nullptr)
		return false;
	std::memset(zeroIn->memory.bytes + at, 0, length);
	std::lock_guard<std::mutex> hold(m_lock);
	zeroIn->free.add(at, length);
	zeroIn->zeroing--;
	if (!zeroIn->dedicated && !zeroIn->doomed)
		classOf(zeroIn->options).open.insert(zeroIn);
	return true;
}

void RgfxSlabs::run()
{
#if defined(__APPLE__)
	pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
	pthread_setname_np("com.reims.rgfx.slabs");
#endif
	for (;;) {
		while (step()) {
			std::lock_guard<std::mutex> hold(m_lock);
			if (m_stop)
				return;
		}
		std::unique_lock<std::mutex> hold(m_lock);
		if (m_stop)
			return;
		const bool work = !m_doomed.empty() || !m_dirtySlabs.empty();
		if (work)
			continue;
		const uint64_t now = nowMs();
		int64_t left = idleWait(now);
		const int64_t logLeft = churnWait(now);
		if (logLeft >= 0 && (left < 0 || logLeft < left))
			left = logLeft;
		if (left < 0)
			m_wake.wait(hold);
		else
			m_wake.wait_for(hold, std::chrono::milliseconds(left + 1));
		if (m_stop)
			return;
	}
}

void RgfxSlabs::decayEmpty(uint64_t now)
{
	std::vector<Slab *> idle;
	uint64_t due = 0;
	for (auto &entry : m_classes) {
		for (Slab *slab : entry.second.slabs) {
			if (slab->used != 0 || slab->doomed)
				continue;
			const uint64_t at = slab->idleSince + kCacheIdleMs;
			if (now >= at)
				idle.push_back(slab);
			else if (due == 0 || at < due)
				due = at;
		}
	}
	for (Slab *slab : idle)
		doom(slab);
	m_emptyDue = due;
}

int64_t RgfxSlabs::idleWait(uint64_t now) const
{
	uint64_t due = m_emptyDue;
	if (!m_cached.empty()) {
		const uint64_t at = m_cached.front()->idleSince + kCacheIdleMs;
		if (due == 0 || at < due)
			due = at;
	}
	if (due == 0)
		return -1;
	return due > now ? static_cast<int64_t>(due - now) : 0;
}

int64_t RgfxSlabs::churnWait(uint64_t now) const
{
	if (m_churnLog == nullptr || !m_churnChanged)
		return -1;
	if (!m_churnLogged)
		return 0;
	const uint64_t due = m_churnLoggedAt + kChurnLogMs;
	return due > now ? static_cast<int64_t>(due - now) : 0;
}

bool RgfxSlabs::churned()
{
	const bool first = !m_churnChanged;
	m_churnChanged = true;
	return first && m_churnLog != nullptr;
}

void RgfxSlabs::logChurn()
{
	Churn counts;
	ChurnLog log = nullptr;
	void *context = nullptr;
	{
		std::lock_guard<std::mutex> hold(m_lock);
		if (m_churnLog == nullptr || !m_churnChanged)
			return;
		const uint64_t now = nowMs();
		if (m_churnLogged && now < m_churnLoggedAt + kChurnLogMs)
			return;
		m_churnChanged = false;
		m_churnLogged = true;
		m_churnLoggedAt = now;
		counts = m_churn;
		log = m_churnLog;
		context = m_churnLogContext;
	}
	log(context, counts);
}

RgfxSlabs::Churn RgfxSlabs::churn()
{
	std::lock_guard<std::mutex> hold(m_lock);
	return m_churn;
}

void RgfxSlabs::setChurnLog(ChurnLog log, void *context)
{
	std::lock_guard<std::mutex> hold(m_lock);
	m_churnLog = log;
	m_churnLogContext = context;
}

RgfxSlabs::Stats RgfxSlabs::stats()
{
	std::lock_guard<std::mutex> hold(m_lock);
	Stats out;
	for (const Slab *slab : m_all) {
		out.slabs++;
		out.slabBytes += slab->memory.size;
		out.dirtyBytes += slab->dirty.bytes;
		out.usedBytes += slab->used;
		if (!slab->dedicated && slab->used == 0 && !slab->doomed)
			out.emptySlabs++;
		if (m_first != nullptr && slab->source == m_first)
			out.firstSlabs++;
	}
	out.cachedSlabs = m_cached.size();
	out.cachedBytes = m_cachedBytes;
	out.dooming = m_doomed.size() + m_dropping.size();
	return out;
}
