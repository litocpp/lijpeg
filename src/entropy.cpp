module lijpeg;
import :entropy;
import :entropy_tables;
import :input;
import :state;
import :types;

using namespace rstd::prelude;

namespace lijpeg
{
namespace
{
struct SequentialAcTable {
    const HuffmanTable&              codes;
    const HuffmanTable::PrefixTable& prefixes;

    [[gnu::always_inline]]
    auto lookup_prefix(unsigned prefix) const noexcept -> HuffmanTable::Prefix {
        return prefixes.lookup(prefix);
    }

    [[gnu::always_inline]]
    auto max_length() const noexcept -> unsigned {
        return codes.max_length();
    }

    [[gnu::always_inline]]
    auto lookup(unsigned length, unsigned code) const noexcept -> Option<u32> {
        return codes.lookup(length, code);
    }
};

auto assign_coefficient(rstd::int32_t& value, rstd::int64_t next) noexcept -> bool {
    constexpr rstd::int64_t max = 2147483647;
    if (next < -max - 1 || next > max) return false;
    value = static_cast<rstd::int32_t>(next);
    return true;
}
auto prepare_huffman_table(State& state, unsigned category, unsigned index, bool use_default)
    -> bool {
    if (state.huffman_defined[usize(category)][usize(index)]) return true;
    if (! use_default) return false;
    auto table = make_default_huffman(category, index);
    if (table.is_err()) return false;
    state.tables[usize(category)][usize(index)]          = table.unwrap();
    state.huffman_defined[usize(category)][usize(index)] = true;
    return true;
}

auto prepare_scan(State& state) -> bool {
    const auto& scan       = state.scan;
    const auto& frame      = state.frame;
    const bool  sequential = frame.header.mode != Mode::Progressive;
    if (sequential) {
        if (scan.ss != 0 || scan.se != 63 || scan.ah != 0 || scan.al != 0) return false;
    } else if (scan.ss > scan.se || scan.se > 63 || scan.al > 13 ||
               (scan.ah != 0 && scan.ah != scan.al + 1) ||
               (scan.ss == 0 ? scan.se != 0 : scan.count != 1)) {
        return false;
    }

    for (unsigned index = 0; index < scan.count; ++index) {
        const auto& entry = scan.components[usize(index)];
        if ((sequential || (scan.ss == 0 && scan.ah == 0)) &&
            ! prepare_huffman_table(state, 0, entry.dc, sequential))
            return false;
        if ((sequential || scan.ss != 0) && ! prepare_huffman_table(state, 1, entry.ac, sequential))
            return false;
        const auto& component = frame.components[usize(entry.index)];
        if (scan.ss != 0 && component.progression[usize(0)] < 0) return false;
        auto expected = scan.ah == 0 ? -1 : static_cast<int>(scan.ah);
        for (auto coefficient = scan.ss; coefficient <= scan.se; ++coefficient)
            if (component.progression[usize(coefficient)] != expected) return false;
    }
    return true;
}
} // namespace

auto EntropyReader::peek(usize ahead, unsigned& value) -> bool {
    auto found = input_->peek(ahead);
    if (found.is_err()) {
        error_ = Some(found.unwrap_err());
        return false;
    }
    value = found.unwrap().to_primitive();
    return true;
}

auto EntropyReader::refill(unsigned required) -> bool {
    while (remaining_ < required) {
        auto bytes = input_->buffered_window();
        if (bytes.is_empty()) {
            auto found = input_->window(usize(1));
            if (found.is_err()) {
                error_ = Some(found.unwrap_err());
                return false;
            }
            bytes = found.unwrap();
        }
        if (bytes.len() >= usize(8) && remaining_ <= 56) {
            array<u8, 8> group;
            rstd::slice_::copy_from_slice(group.as_mut_slice(), bytes.subslice(usize(), usize(8)));
            const auto packed     = u64::from_be_bytes(group).to_primitive();
            const auto complement = ~packed;
            // A zero byte in the complement marks a possible stuffed byte or marker.
            if (((complement - 0x0101010101010101ull) & ~complement & 0x8080808080808080ull) == 0) {
                const auto count = (64 - remaining_) / 8;
                const auto bits  = 8 * count;
                word_            = count == 8 ? packed : (word_ << bits) | (packed >> (64 - bits));
                remaining_ += bits;
                stuffed_ <<= count;
                input_->consume(usize(count));
                continue;
            }
        }
        usize consumed {};
        while (consumed < bytes.len() && remaining_ <= 56) {
            const auto value = bytes[consumed].to_primitive();
            if (value == 0xff) break;
            word_ = (word_ << 8) | value;
            remaining_ += 8;
            ++consumed;
        }
        stuffed_ <<= consumed.to_primitive();
        input_->consume(consumed);
        if (remaining_ >= required) return true;
        if (consumed == bytes.len()) continue;

        unsigned stuffing;
        if (! peek(usize(1), stuffing) || stuffing != 0) return false;
        input_->consume(usize(2));
        word_ = (word_ << 8) | 0xffu;
        remaining_ += 8;
        stuffed_ = (stuffed_ << 1) | 1u;
    }
    return true;
}

auto EntropyReader::leading(unsigned length) const noexcept -> unsigned {
    return static_cast<unsigned>(word_ >> (remaining_ - length)) & ((1u << length) - 1u);
}

auto EntropyReader::discard_padding() noexcept -> bool {
    if (remaining_ >= 8) return false;
    const auto mask = (1u << remaining_) - 1;
    if ((word_ & mask) != mask) return false;
    remaining_ = 0;
    return true;
}

auto EntropyReader::position() const noexcept -> usize {
    // Only whole buffered bytes are still ahead of the logical input position.
    const auto unread   = remaining_ / 8;
    const auto stuffing = u32(stuffed_ & ((1u << unread) - 1u)).count_ones();
    return input_->position() - usize(unread + stuffing.to_primitive());
}

auto EntropyReader::take_error() -> Error {
    if (error_.is_some()) return error_.take().unwrap();
    return Error::InvalidData().at(position());
}

auto EntropyReader::bit(unsigned& value) -> bool {
    if (remaining_ == 0 && ! refill(1)) return false;
    value = (word_ >> --remaining_) & 1u;
    return true;
}

auto EntropyReader::bits(unsigned length, unsigned& value) -> bool {
    if (length == 0) {
        value = 0;
        return true;
    }
    if (remaining_ < length && ! refill(length)) {
        remaining_ = 0;
        return false;
    }
    value = leading(length);
    remaining_ -= length;
    return true;
}

auto EntropyReader::magnitude(unsigned length, rstd::int32_t& value) -> bool {
    unsigned raw;
    if (! bits(length, raw)) return false;
    const auto range = 1u << length;
    const auto bias  = raw * 2 < range ? range - 1 : 0;
    value            = static_cast<rstd::int32_t>(raw) - static_cast<rstd::int32_t>(bias);
    return true;
}

template<typename Table>
[[gnu::always_inline]]
auto EntropyReader::symbol(const Table& table, unsigned& symbol) -> bool {
    unsigned code   = 0;
    unsigned length = 0;
    unsigned limit;
    if (remaining_ == 0 && ! refill(1)) return false;
    if (remaining_ >= HuffmanTable::lookahead) {
        const auto bits   = leading(HuffmanTable::lookahead);
        const auto prefix = table.lookup_prefix(bits);
        if (prefix.length <= HuffmanTable::lookahead) {
            remaining_ -= prefix.length;
            symbol = prefix.symbol;
            return true;
        }
        limit  = table.max_length();
        length = rstd::min(HuffmanTable::lookahead, limit);
        code   = bits >> (HuffmanTable::lookahead - length);
        remaining_ -= length;
    } else {
        const auto buffered = remaining_;
        code                = leading(buffered);
        // Unavailable suffix bits can only select a code that extends beyond the buffer.
        const auto index  = code << (HuffmanTable::lookahead - buffered);
        const auto prefix = table.lookup_prefix(index);
        if (prefix.length <= buffered) {
            remaining_ -= prefix.length;
            symbol = prefix.symbol;
            return true;
        }
        limit = table.max_length();
        if (limit <= buffered) {
            remaining_ -= limit;
            return false;
        }
        // The fallback would consume every buffered bit before reaching this refill.
        remaining_ = 0;
        if (! refill(1)) return false;
        const auto needed = rstd::min(HuffmanTable::lookahead, limit) - buffered;
        code              = (code << needed) | leading(needed);
        const auto completed =
            table.lookup_prefix(code << (HuffmanTable::lookahead - buffered - needed));
        if (completed.length <= buffered + needed) {
            remaining_ -= completed.length - buffered;
            symbol = completed.symbol;
            return true;
        }
        length = buffered + needed;
        remaining_ -= needed;
    }
    while (length < limit) {
        unsigned digit;
        if (! bit(digit)) return false;
        code       = (code << 1) | digit;
        auto value = table.lookup(++length, code);
        if (value.is_some()) {
            symbol = value.unwrap().to_primitive();
            return true;
        }
    }
    return false;
}

auto EntropyReader::restart(unsigned expected) -> bool {
    if (! discard_padding()) return false;
    const auto offset = position();
    auto       marker = next_marker(input_.get_mut());
    if (marker.is_err()) {
        error_ = Some(marker.unwrap_err());
        return false;
    }
    if (marker.unwrap() == 0xd0 + expected) return true;
    error_ = Some(Error::InvalidData().at(offset));
    return false;
}

auto EntropyReader::finish() -> bool {
    unsigned value;
    // Leave the terminating marker for the segment parser, including any fill bytes.
    return discard_padding() && peek(usize(), value) && value == 0xff;
}

template<typename Coefficient, typename Table>
[[gnu::always_inline]]
auto ScanReader::read_sequential_block(Coefficient&        block,
                                       const HuffmanTable& dc_table,
                                       const Table&        ac_table,
                                       rstd::int32_t&      predictor) -> bool {
    unsigned      length;
    rstd::int32_t value;
    if (! input_.symbol(dc_table, length) || length > 11 || ! input_.magnitude(length, value) ||
        ! assign_coefficient(predictor, rstd::int64_t(predictor) + value))
        return false;
    constexpr bool keep_ac = rstd::mtp::same_as<Coefficient, Block>;
    if constexpr (keep_ac)
        block[usize()] = predictor;
    else
        block = predictor;

    for (unsigned index = 1; index < 64;) {
        unsigned symbol;
        if (! input_.symbol(ac_table, symbol)) return false;
        const auto zeros = symbol >> 4;
        length           = symbol & 15u;
        if (length == 0) {
            if (zeros == 0) return true;
            if (zeros != 15 || 64 - index < 16) return false;
            index += 16;
        } else {
            if (length > 10 || zeros > 63 - index) return false;
            index += zeros;
            if constexpr (keep_ac) {
                if (! input_.magnitude(length, value)) return false;
                block[usize(zigzag[usize(index)])] = value;
            } else {
                unsigned ignored;
                if (! input_.bits(length, ignored)) return false;
            }
            ++index;
        }
    }
    return true;
}

template<bool Direct, bool DcOnly>
auto ScanReader::read_sequential_mcu(usize x, usize y) -> bool {
    const auto count = state_->scan.count;
    for (unsigned index = 0; index < count; ++index) {
        const auto& entry     = state_->scan.components[usize(index)];
        auto&       component = state_->frame.components[usize(entry.index)];
        const auto& dc_table  = state_->tables[usize(0)][usize(entry.dc)];
        const auto& ac_table  = state_->tables[usize(1)][usize(entry.ac)];
        auto&       predictor = dc_predictors_[usize(entry.index)];
        const auto  h         = usize(count == 1 ? 1u : component.h);
        const auto  v         = usize(count == 1 ? 1u : component.v);
        const auto  top       = (y * v) * component.block_stride + x * h;
        const auto  ac        = [&]() -> decltype(auto) {
            if constexpr (Direct)
                return SequentialAcTable { ac_table, (*ac_prefixes_)[usize(entry.ac)] };
            else
                return (ac_table);
        };
        const auto& selected_ac = ac();
        const auto  decode_blocks =
            [&]<typename Coefficient>(DecodeBuffer<Coefficient>& blocks) -> bool {
            for (usize row {}; row < v; ++row) {
                const auto first = top + row * component.block_stride;
                if (first > blocks.len() || h > blocks.len() - first) return false;
                for (usize column {}; column < h; ++column) {
                    auto& block = blocks[first + column];
                    if constexpr (rstd::mtp::same_as<Coefficient, Block>) {
                        if (row_storage_) block = Block {};
                    }
                    if (! read_sequential_block(block, dc_table, selected_ac, predictor))
                        return false;
                }
            }
            return true;
        };
        if constexpr (DcOnly) {
            if (component.coefficients.is_Dc()) {
                [[clang::always_inline]]
                if (! decode_blocks(component.coefficients.as_Dc().values))
                    return false;
                continue;
            }
        }
        [[clang::always_inline]]
        if (! decode_blocks(component.coefficients.as_Blocks().values))
            return false;
    }
    return true;
}

auto ScanReader::dc(rstd::int32_t& coefficient, const ScanComponent& entry) -> bool {
    auto quantum = 1u << state_->scan.al;
    if (state_->scan.ah != 0) {
        unsigned correction;
        if (! input_.bit(correction)) return false;
        // DC refinement appends the bit to the signed value's low bits.
        return assign_coefficient(coefficient, rstd::int64_t(coefficient) + correction * quantum);
    }

    unsigned      length;
    rstd::int32_t delta;
    auto&         predictor = dc_predictors_[usize(entry.index)];
    if (! input_.symbol(state_->tables[usize(0)][usize(entry.dc)], length) || length > 11 ||
        ! input_.magnitude(length, delta) ||
        ! assign_coefficient(predictor, rstd::int64_t(predictor) + delta))
        return false;
    return assign_coefficient(coefficient, rstd::int64_t(predictor) * quantum);
}

auto ScanReader::eob_run(unsigned length) -> bool {
    unsigned extra;
    if (! input_.bits(length, extra)) return false;
    eob_blocks_ = (1u << length) + extra;
    return true;
}

template<bool Indexed>
auto ScanReader::ac_first(Block& block, const HuffmanTable& table, const AcBand& band, AcMask& mask)
    -> bool {
    if (eob_blocks_ != 0) {
        --eob_blocks_;
        return true;
    }

    const auto end = band.end;
    for (auto index = band.start; index <= end;) {
        unsigned symbol;
        if (! input_.symbol(table, symbol)) return false;
        auto zeros  = symbol >> 4;
        auto length = symbol & 15u;
        if (length == 0 && zeros == 15) {
            if (end + 1 - index < 16) return false;
            index += 16;
        } else if (length == 0) {
            if (! eob_run(zeros)) return false;
            --eob_blocks_;
            return true;
        } else {
            if (length > 10 || zeros > end - index) return false;
            index += zeros;
            rstd::int32_t value;
            if (! input_.magnitude(length, value) ||
                ! assign_coefficient(block[usize(zigzag[usize(index)])],
                                     rstd::int64_t(value) * band.quantum))
                return false;
            if constexpr (Indexed) mask |= AcMask(1) << index;
            ++index;
        }
    }
    return true;
}

auto ScanReader::refine(rstd::int32_t& coefficient, unsigned quantum) -> bool {
    unsigned correction;
    if (! input_.bit(correction)) return false;
    if (correction == 0) return true;
    rstd::int64_t value     = coefficient;
    const auto    magnitude = value < 0 ? -value : value;
    if ((magnitude & quantum) != 0) return true;
    return assign_coefficient(
        coefficient, value + (value < 0 ? -rstd::int64_t(quantum) : rstd::int64_t(quantum)));
}

template<bool Indexed>
auto ScanReader::refine_rest(Block&   block,
                             unsigned start,
                             unsigned end,
                             unsigned quantum,
                             AcMask   active) -> bool {
    if constexpr (Indexed) {
        while (active != 0) {
            const auto index = static_cast<unsigned>(__builtin_ctzll(active));
            if (! refine(block[usize(zigzag[usize(index)])], quantum)) return false;
            active &= active - 1;
        }
    } else {
        for (auto index = start; index <= end; ++index) {
            auto& coefficient = block[usize(zigzag[usize(index)])];
            if (coefficient != 0 && ! refine(coefficient, quantum)) return false;
        }
    }
    --eob_blocks_;
    return true;
}

template<bool Indexed>
auto ScanReader::ac_refine(Block&              block,
                           const HuffmanTable& table,
                           const AcBand&       band,
                           AcMask&             mask) -> bool {
    const auto quantum = band.quantum;
    const auto end     = band.end;
    auto       index   = band.start;
    AcMask     active {};
    if constexpr (Indexed) active = mask & band.mask;
    if (eob_blocks_ != 0) return refine_rest<Indexed>(block, index, end, quantum, active);

    while (index <= end) {
        unsigned symbol;
        if (! input_.symbol(table, symbol)) return false;
        auto zeros  = symbol >> 4;
        auto length = symbol & 15u;
        if (length == 0 && zeros != 15) {
            if (! eob_run(zeros)) return false;
            return refine_rest<Indexed>(block, index, end, quantum, active);
        }

        rstd::int32_t value = 0;
        if (length != 0) {
            unsigned sign;
            if (length != 1 || ! input_.bit(sign)) return false;
            auto step = static_cast<rstd::int32_t>(quantum);
            value     = sign != 0 ? step : -step;
        }
        // The run counts zeros only. A nonzero coefficient always consumes its refinement bit.
        auto zeros_to_visit = zeros + 1;
        if constexpr (Indexed) {
            while (index <= end) {
                const auto next =
                    active != 0 ? static_cast<unsigned>(__builtin_ctzll(active)) : end + 1;
                const auto gap = next - index;
                if (zeros_to_visit <= gap) {
                    index += zeros_to_visit;
                    zeros_to_visit = 0;
                    break;
                }
                zeros_to_visit -= gap;
                if (active == 0 || ! refine(block[usize(zigzag[usize(next)])], quantum))
                    return false;
                index = next + 1;
                active &= active - 1;
            }
        } else {
            while (index <= end) {
                auto& coefficient = block[usize(zigzag[usize(index++)])];
                if (coefficient != 0) {
                    if (! refine(coefficient, quantum)) return false;
                } else if (--zeros_to_visit == 0) {
                    break;
                }
            }
        }
        if (zeros_to_visit != 0) return false;
        if (value != 0) {
            block[usize(zigzag[usize(index - 1)])] = value;
            if constexpr (Indexed) mask |= AcMask(1) << (index - 1);
        }
    }
    return true;
}

auto ScanReader::read_dc_block(Component& component, const ScanComponent& entry, usize x, usize y)
    -> bool {
    const auto index = y * component.block_stride + x;
    if (component.coefficients.is_Dc()) {
        auto& values = component.coefficients.as_Dc().values;
        return index < values.len() && dc(values[index], entry);
    }
    auto& blocks = component.coefficients.as_Blocks().values;
    return index < blocks.len() && dc(blocks[index][usize()], entry);
}

auto ScanReader::read_dc_mcu(usize x, usize y) -> bool {
    if (state_->scan.count == 1) {
        const auto& entry = state_->scan.components[usize(0)];
        return read_dc_block(state_->frame.components[usize(entry.index)], entry, x, y);
    }
    for (unsigned index = 0; index < state_->scan.count; ++index) {
        const auto& entry     = state_->scan.components[usize(index)];
        auto&       component = state_->frame.components[usize(entry.index)];
        for (unsigned row = 0; row < component.v; ++row) {
            for (unsigned column = 0; column < component.h; ++column) {
                if (! read_dc_block(component,
                                    entry,
                                    x * usize(component.h) + usize(column),
                                    y * usize(component.v) + usize(row)))
                    return false;
            }
        }
    }
    return true;
}

ScanReader::ScanReader(State& state, Input& input, bool row_storage, bool dc_only)
    : state_(mut_ref<State>::from_ref(state)),
      input_(input),
      columns_(state.frame.mcu_cols),
      rows_(state.frame.mcu_rows),
      interval_remaining_(state.restart_interval),
      row_storage_(row_storage),
      dc_only_(dc_only) {
    if (state.scan.count == 1) {
        const auto& component =
            state.frame.components[usize(state.scan.components[usize(0)].index)];
        columns_ = component.blocks_wide;
        rows_    = component.blocks_high;
    }
    // Amortize deriving the prefix tables across a sufficiently large sequential scan.
    constexpr usize minimum_mcus(1024);
    if (state.frame.header.mode != Mode::Progressive && columns_ * rows_ >= minimum_mcus) {
        array<HuffmanTable::PrefixTable, 4> prefixes;
        array<bool, 4>                      seen {};
        for (unsigned index = 0; index < state.scan.count; ++index) {
            const auto table_index = usize(state.scan.components[usize(index)].ac);
            if (seen[table_index]) continue;
            seen[table_index]     = true;
            prefixes[table_index] = state.tables[usize(1)][table_index].derive_prefix_table();
        }
        ac_prefixes_ = Some(rstd::move(prefixes));
    }
}

auto ScanReader::supports_rows(const State& state) noexcept -> bool {
    return state.frame.header.mode == Mode::Baseline && state.scan.count == state.frame.count;
}

auto ScanReader::open(State& state, Input& input, bool row_storage) -> JpegResult<ScanReader> {
    if (row_storage && ! supports_rows(state))
        return Err(Error::Unsupported().at(input.position()));
    if (! prepare_scan(state)) return Err(Error::InvalidData().at(input.position()));
    return Ok(ScanReader(state, input, row_storage, state.frame.has_dc_storage()));
}

auto ScanReader::read_row() -> JpegResult<empty> {
    if (failed_ || rows_read_ == rows_) return Err(Error::InvalidState().at(input_.position()));
    const auto y                = row_storage_ ? usize() : rows_read_;
    const auto restart_interval = state_->restart_interval;
    const auto decode_row       = [&](const auto& read) -> JpegResult<empty> {
        for (usize x {}; x < columns_; ++x) {
            if (restart_interval != 0 && interval_remaining_ == 0) {
                if (eob_blocks_ != 0 || ! input_.restart(next_restart_)) {
                    failed_ = true;
                    return Err(input_.take_error());
                }
                next_restart_       = (next_restart_ + 1) & 7;
                interval_remaining_ = restart_interval;
                for (auto& predictor : dc_predictors_) predictor = 0;
            }
            if (! read(x, y)) {
                failed_ = true;
                return Err(input_.take_error());
            }
            if (restart_interval != 0) --interval_remaining_;
        }
        ++rows_read_;
        return Ok(empty {});
    };
    if (state_->frame.header.mode != Mode::Progressive) {
        if (dc_only_) {
            if (ac_prefixes_.is_some())
                return decode_row([&](usize x, usize row) {
                    return read_sequential_mcu<true, true>(x, row);
                });
            return decode_row([&](usize x, usize row) {
                return read_sequential_mcu<false, true>(x, row);
            });
        }
        if (ac_prefixes_.is_some())
            return decode_row([&](usize x, usize row) {
                return read_sequential_mcu<true>(x, row);
            });
        return decode_row([&](usize x, usize row) {
            return read_sequential_mcu<false>(x, row);
        });
    }
    const auto& scan = state_->scan;
    if (scan.ss == 0) {
        return decode_row([&](usize x, usize row) {
            return read_dc_mcu(x, row);
        });
    }

    const auto&      entry     = scan.components[usize()];
    auto&            component = state_->frame.components[usize(entry.index)];
    auto&            masks     = state_->frame.ac_masks;
    const auto&      table     = state_->tables[usize(1)][usize(entry.ac)];
    constexpr AcMask all       = ~AcMask {};
    const AcBand     band {
        scan.ss, scan.se, 1u << scan.al, (all << scan.ss) & (all >> (63 - scan.se))
    };
    const auto decode_ac_row = [&]<bool Indexed, bool Refine>() {
        const auto read = [&](Block& block, AcMask& mask) {
            if constexpr (Refine)
                return ac_refine<Indexed>(block, table, band, mask);
            else
                return ac_first<Indexed>(block, table, band, mask);
        };
        if (component.coefficients.is_Dc()) {
            // Only the nonzero positions affect later AC refinement reads.
            Block discarded {};
            return decode_row([&](usize x, usize row) {
                const auto index = component.ac_mask_offset + row * component.block_stride + x;
                return index < masks.len() && read(discarded, masks[index]);
            });
        }
        auto& blocks = component.coefficients.as_Blocks().values;
        return decode_row([&](usize x, usize row) {
            const auto index = row * component.block_stride + x;
            if (index >= blocks.len()) return false;
            AcMask unused {};
            auto&  mask = Indexed ? masks[component.ac_mask_offset + index] : unused;
            return read(blocks[index], mask);
        });
    };
    const auto indexed = ! masks.is_empty();
    if (scan.ah == 0)
        return indexed ? decode_ac_row.operator()<true, false>()
                       : decode_ac_row.operator()<false, false>();
    return indexed ? decode_ac_row.operator()<true, true>()
                   : decode_ac_row.operator()<false, true>();
}

auto ScanReader::finish() -> JpegResult<empty> {
    if (failed_ || rows_read_ != rows_) return Err(Error::InvalidState().at(input_.position()));
    if (finished_) return Ok(empty {});
    if (eob_blocks_ != 0 || ! input_.finish()) {
        failed_ = true;
        return Err(input_.take_error());
    }

    state_->position = input_.position();
    const auto& scan = state_->scan;
    for (unsigned index = 0; index < scan.count; ++index) {
        auto& component = state_->frame.components[usize(scan.components[usize(index)].index)];
        for (auto coefficient = scan.ss; coefficient <= scan.se; ++coefficient)
            component.progression[usize(coefficient)] = static_cast<int>(scan.al);
    }
    finished_ = true;
    return Ok(empty {});
}

auto decode_scan(State& state, Input& input) -> JpegResult<empty> {
    auto opened = ScanReader::open(state, input);
    if (opened.is_err()) return Err(opened.unwrap_err());
    auto scan = opened.unwrap();
    while (scan.rows_read() < scan.rows()) {
        auto row = scan.read_row();
        if (row.is_err()) return row;
    }
    return scan.finish();
}
} // namespace lijpeg
