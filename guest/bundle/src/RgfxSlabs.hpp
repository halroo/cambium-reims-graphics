/*
 * RgfxSlabs: 4 KiB sub-allocator for small Shared buffers over direct in-process
 * M2vApi Shared placement heaps (RgfxDirectSlabSource).
 */

#ifndef RGFX_SLABS_HPP_
#define RGFX_SLABS_HPP_

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

class RgfxSerializer;

class RgfxSlabSource {
public:
	struct Memory {
		uint8_t *bytes = nullptr;
		uint64_t size = 0;
		bool zeroed = false;
		uint64_t gpuAddress = 0;
	};

	struct Heap {
		uint64_t objId = 0;
		uint64_t gpuAddress = 0;
		bool ownsAddress = false;
	};

	struct Made {
		uint64_t objId = 0;
		uint64_t gpuAddress = 0;
		bool ownsAddress = false;
	};

	virtual ~RgfxSlabSource() = default;

	virtual uint64_t unit() const = 0;
	virtual bool serves(uint32_t options, uint64_t size, bool dedicated) const { return true; }
	virtual uint64_t smallMax() const { return kSmallMax; }
	virtual uint64_t slabMax() const { return kSlabMax; }
	virtual bool inRegion() const { return false; }

	static constexpr uint64_t kSmallMax = 1ull << 20;
	static constexpr uint64_t kSlabMax = 2ull << 20;

	virtual uint64_t capacity() const = 0;
	virtual bool heaped(uint32_t options) const = 0;
	virtual bool heapedSlab(uint64_t /*size*/, uint32_t options, bool /*dedicated*/) const
	{
		return heaped(options);
	}

	virtual bool take(uint64_t size, bool heap, Memory *out) = 0;
	virtual void give(const Memory &memory) = 0;
	virtual bool makeHeap(Memory &memory, uint32_t options, Heap *out) = 0;
	virtual void dropHeap(const Heap &heap) = 0;
	virtual bool makeBuffer(const Memory &memory, const Heap &heap, uint64_t offset,
	                        uint64_t length, uint32_t options, Made *out) = 0;

	virtual uint32_t classOptions(uint32_t options) const { return options; }
	virtual bool overCopy(uint32_t /*options*/) const { return false; }
	virtual bool makeOverCopy(const Made &, uint64_t, uint32_t, uint64_t, Made *) { return false; }
	virtual void dropCopy(const Made &, std::function<void()> then) { then(); }
};

/// Direct in-process slab source backed by `M2vApi::heap_create` (`Shared` placement heaps)
/// and `M2vApi::buffer_create_in_heap`.
class RgfxDirectSlabSource : public RgfxSlabSource {
public:
	RgfxDirectSlabSource(RgfxSerializer &serializer, uint64_t capacity);

	uint64_t unit() const override { return kUnit; }
	bool serves(uint32_t options, uint64_t size, bool dedicated) const override;
	uint64_t capacity() const override { return m_capacity; }
	bool heaped(uint32_t options) const override;
	bool take(uint64_t size, bool heap, Memory *out) override;
	void give(const Memory &memory) override;
	bool makeHeap(Memory &memory, uint32_t options, Heap *out) override;
	void dropHeap(const Heap &heap) override;
	bool makeBuffer(const Memory &memory, const Heap &heap, uint64_t offset, uint64_t length,
	                uint32_t options, Made *out) override;

	static constexpr uint64_t kUnit = 0x4000; // 16 KiB Metal heap page

private:
	RgfxSerializer &m_serializer;
	uint64_t m_capacity;
};

class RgfxSlabs {
public:
	struct Range {
		const void *slab = nullptr;
		uint64_t offset = 0;
		uint64_t size = 0;
		uint8_t *contents = nullptr;
		uint64_t zeroFrom = UINT64_MAX;
	};

	struct Stats {
		uint64_t slabs = 0;
		uint64_t slabBytes = 0;
		uint64_t emptySlabs = 0;
		uint64_t cachedSlabs = 0;
		uint64_t cachedBytes = 0;
		uint64_t dirtyBytes = 0;
		uint64_t dooming = 0;
		uint64_t usedBytes = 0;
		uint64_t firstSlabs = 0;
	};

	struct Churn {
		uint64_t classMade = 0;
		uint64_t classMadeBytes = 0;
		uint64_t emptied = 0;
		uint64_t refilled = 0;
		uint64_t refilledBytes = 0;
		uint64_t emptyLetGo = 0;
		uint64_t dedicatedMade = 0;
		uint64_t dedicatedReused = 0;
		uint64_t dedicatedReusedBytes = 0;
	};

	typedef void (*ChurnLog)(void *context, const Churn &churn);

	explicit RgfxSlabs(RgfxSlabSource &source);
	void setFirst(RgfxSlabSource *first);
	~RgfxSlabs();

	RgfxSlabs(const RgfxSlabs &) = delete;
	RgfxSlabs &operator=(const RgfxSlabs &) = delete;

	bool start();
	bool take(uint64_t length, uint32_t options, uint64_t keep, Range *out);
	bool makeBuffer(const Range &range, uint64_t length, uint32_t options,
	                RgfxSlabSource::Made *out);

	bool overCopy(uint32_t options) const { return m_source.overCopy(options); }
	bool inRegion() const { return m_source.inRegion(); }

	typedef uint64_t (*Clock)(void *context);
	void setClock(Clock now, void *context);

	void give(const Range &range);
	bool reclaim();
	bool step();
	Stats stats();
	Churn churn();
	void setChurnLog(ChurnLog log, void *context);

	static constexpr uint64_t kChurnLogMs = 5000;
	static constexpr uint64_t kGranule = 0x1000;
	static constexpr uint64_t kSmallMax = RgfxSlabSource::kSmallMax;
	static constexpr uint64_t kSlabMax = RgfxSlabSource::kSlabMax;
	static constexpr uint64_t kSlabFirst = 128ull << 10;
	static constexpr uint64_t kZeroPiece = 256ull << 10;
	static constexpr uint64_t kCacheIdleMs = 2000;
	static constexpr unsigned kEmptyKept = 2;

private:
	struct Runs {
		std::map<uint64_t, uint64_t> runs;
		uint64_t bytes = 0;
		void add(uint64_t at, uint64_t length);
		bool takeFirstFit(uint64_t length, uint64_t *at);
		bool takeAt(uint64_t at, uint64_t length);
		void cut(uint64_t at, uint64_t length, std::vector<std::pair<uint64_t, uint64_t>> *out);
	};

	struct Slab {
		RgfxSlabSource *source = nullptr;
		RgfxSlabSource::Memory memory;
		RgfxSlabSource::Heap heap;
		uint32_t options = 0;
		bool dedicated = false;
		uint64_t serial = 0;
		Runs free;
		Runs dirty;
		uint64_t used = 0;
		uint32_t zeroing = 0;
		bool doomed = false;
		uint64_t idleSince = 0;
		std::map<uint64_t, RgfxSlabSource::Made> copies;
	};

	struct BySerial {
		bool operator()(const Slab *a, const Slab *b) const { return a->serial < b->serial; }
	};

	struct Class {
		std::vector<Slab *> slabs;
		std::set<Slab *, BySerial> open;
		uint64_t nextSize = kSlabFirst;
		unsigned empty = 0;
	};

	Slab *makeSlab(RgfxSlabSource &source, uint64_t size, uint32_t options, bool dedicated,
	               bool *refused);
	uint64_t cachedBytesOf(const RgfxSlabSource *source) const;
	bool takeIn(Slab *slab, uint64_t size, uint64_t keep,
	            std::vector<std::pair<uint64_t, uint64_t>> *zero, uint64_t *at);
	void doom(Slab *slab);
	void uncache(Slab *slab);
	size_t dropDoomed(bool evict);
	void drop(Slab *slab);
	bool waitForDrops();
	void giveBack(const Range &range);
	Class &classOf(uint32_t options);
	void decayEmpty(uint64_t now);
	int64_t idleWait(uint64_t now) const;
	int64_t churnWait(uint64_t now) const;
	void logChurn();
	bool churned();
	void run();
	uint64_t nowMs() const;

	RgfxSlabSource &m_source;
	RgfxSlabSource *m_first = nullptr;
	std::mutex m_lock;
	std::condition_variable m_wake;
	std::map<uint32_t, Class> m_classes;
	std::set<Slab *> m_all;
	std::vector<Slab *> m_cached;
	uint64_t m_cachedBytes = 0;
	uint64_t m_emptyDue = 0;
	Clock m_clock = nullptr;
	void *m_clockContext = nullptr;
	std::vector<Slab *> m_doomed;
	std::set<uint64_t> m_dropping;
	std::condition_variable m_dropped;
	std::set<Slab *, BySerial> m_dirtySlabs;
	uint64_t m_nextSerial = 1;
	Churn m_churn;
	bool m_churnChanged = false;
	bool m_churnLogged = false;
	uint64_t m_churnLoggedAt = 0;
	ChurnLog m_churnLog = nullptr;
	void *m_churnLogContext = nullptr;
	std::thread m_thread;
	bool m_running = false;
	bool m_stop = false;
};

#endif // RGFX_SLABS_HPP_
