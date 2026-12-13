module;
#include <rstd/enum.hpp>
export module lijpeg:state;
import :types;
import :entropy_tables;

using namespace rstd::prelude;

namespace lijpeg
{
using Block  = array<rstd::int32_t, 64>;
using AcMask = rstd::uint64_t;
using rstd::alloc::SharedAllocator;
template<typename T>
using DecodeBuffer                       = ::alloc::vec::Vec<T, SharedAllocator>;
inline constexpr unsigned max_components = 4;

struct DcOnlyComponents {
    unsigned mask {};

    constexpr void add(unsigned component) noexcept { mask |= 1u << component; }
    constexpr auto contains(unsigned component) const noexcept -> bool {
        return (mask & (1u << component)) != 0;
    }
};

class Coefficients {
    RSTD_ENUM_DEFAULT(Coefficients,
                      (Blocks),
                      (Blocks, (DecodeBuffer<Block> values;)),
                      (Dc, (DecodeBuffer<rstd::int32_t> values;)))

public:
    auto bytes() const noexcept -> usize {
        if (is_Dc()) return as_Dc().values.capacity() * usize(sizeof(rstd::int32_t));
        return as_Blocks().values.capacity() * usize(sizeof(Block));
    }
};

struct Component {
    unsigned       id {}, h {}, v {}, quant_table {};
    usize          sample_width {}, sample_height {};
    usize          blocks_wide {}, blocks_high {}, block_stride {}, padded_rows {};
    Coefficients   coefficients;
    usize          ac_mask_offset {};
    array<int, 64> progression {};
    array<u16, 64> quantization {};
    bool           quant_set = false;
};

struct Frame {
    Header                           header;
    unsigned                         count {}, max_h {}, max_v {};
    usize                            mcu_cols {}, mcu_rows {};
    array<Component, max_components> components;
    DecodeBuffer<AcMask>             ac_masks;
    SharedAllocator                  working;

    auto has_dc_storage() const noexcept -> bool {
        for (unsigned i = 0; i < count; ++i)
            if (components[usize(i)].coefficients.is_Dc()) return true;
        return false;
    }
};

struct ScanComponent {
    unsigned index, dc, ac;
};

struct Scan {
    unsigned                             count {};
    array<ScanComponent, max_components> components {};
    unsigned                             ss {}, se {}, ah {}, al {};
};

struct State {
    DecodeLimits                     limits;
    Frame                            frame;
    array<array<HuffmanTable, 4>, 2> tables {};
    array<array<bool, 4>, 2>         huffman_defined {};
    unsigned                         restart_interval {};
    Scan                             scan;
    usize                            position {};
    array<array<u16, 64>, 4>         quantization_tables {};
    array<bool, 4>                   quantization_defined {};
    array<bool, 4>                   quantization_wide {};
    bool                             jfif = false;
    Option<u8>                       adobe_transform;
    bool                             saw_scan = false;
};

inline constexpr array<unsigned, 64> zigzag { 0u,  1u,  8u,  16u, 9u,  2u,  3u,  10u, 17u, 24u, 32u,
                                              25u, 18u, 11u, 4u,  5u,  12u, 19u, 26u, 33u, 40u, 48u,
                                              41u, 34u, 27u, 20u, 13u, 6u,  7u,  14u, 21u, 28u, 35u,
                                              42u, 49u, 56u, 57u, 50u, 43u, 36u, 29u, 22u, 15u, 23u,
                                              30u, 37u, 44u, 51u, 58u, 59u, 52u, 45u, 38u, 31u, 39u,
                                              46u, 53u, 60u, 61u, 54u, 47u, 55u, 62u, 63u };
} // namespace lijpeg
