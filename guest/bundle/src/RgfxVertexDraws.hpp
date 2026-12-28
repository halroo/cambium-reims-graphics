/* SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later */
#ifndef RGFX_VERTEX_DRAWS_HPP_
#define RGFX_VERTEX_DRAWS_HPP_

#include "m2v_unix_ffi.h"

// Only the command buffer's upload arena supplies these handles. Its chunks
// stay live through endEncoding even with unretained application resources.
// A segment replays the ordinary commands and never queues borrowed handles.
class RgfxVertexDraws {
public:
	void bind(const M2vApi *api, M2vRenderEnc *enc, uint64_t buffer, uint64_t offset, uint64_t index)
	{
		// A run of offsets can only share a draw within one upload allocation.
		// Send the tail before the next chunk would split the run.
		if (m_bound || (m_count && m_entries[m_count - 1].buffer != buffer))
			flush(api, enc);
		auto &entry = m_entries[m_count];
		entry.buffer = buffer;
		entry.offset = offset;
		entry.index = index;
		m_bound = true;
	}

	bool draw(const M2vApi *api, M2vRenderEnc *enc, uint64_t type, uint64_t start, uint64_t count)
	{
		if (!m_bound)
			return false;
		auto &entry = m_entries[m_count++];
		entry.primitive_type = type;
		entry.vertex_start = start;
		entry.vertex_count = count;
		m_bound = false;
		if (m_count == kCapacity)
			flush(api, enc);
		return true;
	}

	void clear()
	{
		m_count = 0;
		m_bound = false;
	}

	// A lone binding must be visible to offset changes and indexed draws.
	void flush(const M2vApi *api, M2vRenderEnc *enc)
	{
		if (m_count == 0 && !m_bound)
			return;
		if (m_count != 0)
			api->render_vertex_draws(enc, m_entries, m_count);
		if (m_bound) {
			const auto &entry = m_entries[m_count];
			api->render_set_vertex_buffer(enc, entry.buffer, entry.offset, entry.index);
		}
		clear();
	}

private:
	static constexpr size_t kCapacity = 32;
	size_t m_count = 0;
	bool m_bound = false;
	M2vVertexDraw m_entries[kCapacity];
};

#endif // RGFX_VERTEX_DRAWS_HPP_
