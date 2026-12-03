export module lijpeg:state;
import :types;
import :entropy_tables;

using namespace rstd::prelude;

namespace lijpeg
{
using Block                              = array<rstd::int32_t, 64>;
inline constexpr unsigned max_components = 4;

struct Component {
    unsigned       id {}, h {}, v {}, quant_table {};
    usize          sample_width {}, sample_height {};
    usize          blocks_wide {}, blocks_high {}, block_stride {}, padded_rows {};
    Vec<Block>     blocks;
    array<int, 64> progression {};
    array<u16, 64> quantization {};
    bool           quant_set = false;
};

struct Frame {
    Header    header;
    unsigned  count {}, max_h {}, max_v {};
    usize     mcu_cols {}, mcu_rows {};
    Component components[max_components];
};

struct ScanComponent {
    unsigned index, dc, ac;
};

struct Scan {
    unsigned      count {};
    ScanComponent components[max_components] {};
    unsigned      ss {}, se {}, ah {}, al {};
};

struct State {
    Frame          frame;
    HuffmanTable   tables[2][4] {};
    bool           huffman_defined[2][4] {};
    unsigned       restart_interval {};
    Scan           scan;
    usize          position {};
    array<u16, 64> quantization_tables[4] {};
    bool           quantization_defined[4] {};
    bool           quantization_wide[4] {};
    bool           jfif = false;
    Option<u8>     adobe_transform;
    bool           saw_scan = false;
};

inline constexpr unsigned zigzag[64] { 0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18,
                                       11, 4,  5,  12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
                                       13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43,
                                       36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45,
                                       38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63 };
} // namespace lijpeg
