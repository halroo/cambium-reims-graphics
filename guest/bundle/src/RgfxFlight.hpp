/* SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later */
#ifndef RGFX_FLIGHT_HPP_
#define RGFX_FLIGHT_HPP_

#include <atomic>
#include <cstdint>
#include <memory>

// The holder of an unretained command buffer owns its Metal objects. Completion
// can still arrive after a wrapper has gone away. Share only the counter with
// the buffer, never a reference (or a borrowed pointer) to the wrapper.
class RgfxBorrowedFlight {
public:
	std::atomic<uint32_t> pending{0};

	struct Drop {
		void operator()(RgfxBorrowedFlight *p) const
		{
			if (p->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
				delete p;
		}
	};
	using Ref = std::unique_ptr<RgfxBorrowedFlight, Drop>;

	Ref acquire()
	{
		refs.fetch_add(1, std::memory_order_relaxed);
		return Ref(this);
	}

private:
	std::atomic<uint32_t> refs{1};
};

// A view shares its backing resource's slot. Ordinary retained buffers keep the
// resource alive and use the inline count without allocation or reference churn.
class RgfxFlightSlot {
public:
	std::atomic<uint32_t> retained{0};

	~RgfxFlightSlot()
	{
		if (auto *p = borrowed.load(std::memory_order_relaxed))
			RgfxBorrowedFlight::Drop{}(p);
	}

	RgfxBorrowedFlight::Ref borrow()
	{
		auto *p = borrowed.load(std::memory_order_acquire);
		if (!p) {
			auto *fresh = new RgfxBorrowedFlight;
			if (borrowed.compare_exchange_strong(p, fresh, std::memory_order_acq_rel))
				p = fresh;
			else
				delete fresh;
		}
		return p->acquire();
	}

	bool idle() const
	{
		if (retained.load() != 0)
			return false;
		auto *p = borrowed.load(std::memory_order_acquire);
		return !p || (p->pending.load() == 0 && retained.load() == 0);
	}

private:
	std::atomic<RgfxBorrowedFlight *> borrowed{nullptr};
};

#endif // RGFX_FLIGHT_HPP_
