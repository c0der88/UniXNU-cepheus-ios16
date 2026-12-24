#include "air_to_nir/air_to_nir_cabi.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

static std::vector<uint8_t> read_file(const char *path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    auto sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.read(reinterpret_cast<char *>(buf.data()), sz);
    return buf;
}

static void compile_one(NmAirCompiler *c, const std::vector<uint8_t> &mtlb,
                        const char *entry, uint32_t flags, const char *tag) {
    NmAirCompileRequest req{};
    req.metallib_bytes = mtlb.data();
    req.metallib_size = mtlb.size();
    req.function_name = entry;
    req.flags = flags;
    if (std::strstr(entry, "compute")) {
        req.local_size_override[0] = 64;
        req.local_size_override[1] = 1;
        req.local_size_override[2] = 1;
    }

    NmAirCompiledShader sh{};
    NmAirStatus st = nm_air_compile(c, &req, &sh);
    std::printf("=== %s [%s] status=%d (%s) ===\n",
                entry, tag, static_cast<int>(st),
                sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
    if (st == NM_AIR_OK) {
        const auto &r = sh.reflection;
        std::printf("  stage=%u binary_bytes=%u sizedwords=%u full_fp=%u half_fp=%u constlen=%u "
                    "wgid_const=0x%x local_id_reg=0x%x imm_words=%u bind_count=%u flags=0x%x\n",
                    r.stage, r.binary_bytes, r.sizedwords,
                    r.full_reg_footprint, r.half_reg_footprint, r.constlen_vec4s,
                    r.cs_wgid_constid, r.cs_local_id_regid,
                    r.imm_word_count, r.binding_count, r.flags);
        std::printf("  local_size=%ux%ux%u consts_ubo_idx=%d const_off=%u const_sz=%u "
                    "cs_wgsize_const=0x%x cs_num_wgs_const=0x%x branchstack=%u\n",
                    r.local_size[0], r.local_size[1], r.local_size[2],
                    r.consts_ubo_idx, r.constant_data_offset, r.constant_data_size,
                    r.cs_wgsize_constid, r.cs_num_workgroups_constid, r.branchstack);
        for (uint32_t i = 0; i < r.binding_count; ++i) {
            const auto &b = r.bindings[i];
            std::printf("  bind[%u]: kind=%u metal_idx=%u desc_set=%u desc_slot=%u access=0x%x name=%s\n",
                        i, b.kind, b.metal_index, b.desc_set, b.desc_slot, b.access, b.name);
        }
        if (sh.disasm_utf8) {
            std::printf("--- IR3 DISASM ---\n%s\n", sh.disasm_utf8);
        }
    }
    nm_air_shader_free(&sh);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s test-shaders.metallib\n", argv[0]);
        return 1;
    }
    auto mtlb = read_file(argv[1]);
    if (mtlb.empty()) {
        std::fprintf(stderr, "Failed to read %s\n", argv[1]);
        return 2;
    }
    NmAirCompiler *c = nullptr;
    NmAirStatus st = nm_air_compiler_create(NM_AIR_CHIP_ADRENO_640, &c);
    if (st != NM_AIR_OK || !c) {
        std::fprintf(stderr, "nm_air_compiler_create(A640) failed: %d\n", static_cast<int>(st));
        return 3;
    }
    std::printf("Created A640 compiler (has_mesa=%d rev=%s)\n",
                nm_air_compiler_has_mesa_backend(c), nm_air_compiler_revision());

    const uint32_t base = NM_AIR_FLAG_CAPTURE_DISASM;
    compile_one(c, mtlb, "cepheus_compute_scale", base | NM_AIR_FLAG_BINDLESS, "bindless");
    compile_one(c, mtlb, "cepheus_tri_vs", base | NM_AIR_FLAG_BINDLESS, "bindless");
    compile_one(c, mtlb, "cepheus_tri_fs", base | NM_AIR_FLAG_BINDLESS, "bindless");
    nm_air_compiler_destroy(c);
    return 0;
}
