"""Minimal patches to sokrypton/colabfold-cuda for Foldism & Platofold.

Adds:
1. af3 (cf-af3):
   - --trunk-only              Stop after writing trunk embeddings & distogram.
   - --load-embeddings=PREFIX  Inject fused (s, z) from PREFIX_{single,pair}_embeddings.npy.
   - --cleanup-recycles=N      Run N cleanup recycle passes from loaded (s, z) (default 0).
   - --save-pae-logits         Write <stem>_pae_logits.npy [N, N, bins] for native actifpTM.
2. ef2 (cf-ef2):
   - --save-pae-logits         Write <stem>_pae_logits.npy [T, T, bins] for native actifpTM.
3. af2 (cf-af2):
   - Under --raw-confidences, also write <stem>_pair.f32 [L, L, 128] when the
     quantized multimer bundle lacks distogram_head weights.
"""

from __future__ import annotations

import sys
from pathlib import Path

READ_NPY_HELPER = r"""
static std::vector<float> readNpyF32(const std::string& path, size_t expected) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { fprintf(stderr, "Error: cannot read %s\n", path.c_str()); lfExit(1); }
  unsigned char magic[8];
  if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "\x93NUMPY", 6) != 0) {
    fclose(f); fprintf(stderr, "Error: invalid npy header in %s\n", path.c_str()); lfExit(1);
  }
  uint32_t hlen = 0;
  if (magic[6] == 1) { uint16_t l16 = 0; if (fread(&l16, 2, 1, f) != 1) lfExit(1); hlen = l16; }
  else { if (fread(&hlen, 4, 1, f) != 1) lfExit(1); }
  if (fseek(f, (long)hlen, SEEK_CUR) != 0) { fclose(f); lfExit(1); }
  std::vector<float> data(expected);
  size_t got = fread(data.data(), sizeof(float), expected, f);
  fclose(f);
  if (got != expected) {
    fprintf(stderr, "Error: %s has %zu floats, expected %zu\n", path.c_str(), got, expected);
    lfExit(1);
  }
  return data;
}
"""

EF2_WRITE_NPY_HELPER = r"""
inline void writeEf2NpyF32(const std::string& path, const std::vector<float>& data, size_t d0, size_t d1, size_t d2) {
  std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': ("
      + std::to_string(d0) + "," + std::to_string(d1) + "," + std::to_string(d2) + "), }";
  size_t total = 10 + header.size() + 1;
  header += std::string((64 - total % 64) % 64, ' ') + "\n";
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); lfExit(1); }
  const char magic[] = "\x93NUMPY\x01\x00";
  fwrite(magic, 1, 8, f);
  uint16_t len = (uint16_t)header.size(); fwrite(&len, 2, 1, f);
  fwrite(header.data(), 1, header.size(), f);
  fwrite(data.data(), sizeof(float), data.size(), f);
  fclose(f);
}
"""


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    count = src.count(old)
    if count != 1:
        raise RuntimeError(f"Patch anchor '{label}' matched {count} times (expected 1)")
    return src.replace(old, new, 1)


def patch_af3(root: Path) -> None:
    # 1. af3/src/confidence.cuh
    conf_path = root / "af3/src/confidence.cuh"
    csrc = conf_path.read_text()
    if "SAVE_PAE_LOGITS" not in csrc:
        csrc = _replace_once(
            csrc,
            "struct ConfidenceOut { std::vector<float> plddt, pae, pde, tmTerm; double meanPlddt, ptm, iptm; };",
            "inline bool SAVE_PAE_LOGITS = false;\n"
            "struct ConfidenceOut { std::vector<float> plddt, pae, pde, tmTerm, paeLogits; int paeBins = 0; double meanPlddt, ptm, iptm; };",
            "af3 ConfidenceOut struct",
        )
        csrc = _replace_once(
            csrc,
            "    for (size_t r0 = 0; r0 < pairs; r0 += rowsPer) {\n"
            "      size_t cnt = std::min(rowsPer, pairs - r0);\n"
            '      chunkLogits(headNorm(ownRows(r0, cnt), ln, cnt, C, "paeLogitsLn"), r0, cnt, "paeLogits", "paeInterLogits");\n'
            "      expectationK<<<blocks(cnt), 256, 0, STREAM>>>(logits, pae + r0, pairMask + r0, cnt, NB, dCentres, 0, 1.f, tmTerm + r0, dPerBin);\n"
            "      tmChainK<<<blocks(cnt), 256, 0, STREAM>>>(logits, tmChain + r0, cnt, r0, n, NB, ct.chainOf, ct.nc, ct.tables);\n"
            "    }",
            "    if (SAVE_PAE_LOGITS) { out.paeLogits.resize(pairs * NB); out.paeBins = NB; }\n"
            "    for (size_t r0 = 0; r0 < pairs; r0 += rowsPer) {\n"
            "      size_t cnt = std::min(rowsPer, pairs - r0);\n"
            '      chunkLogits(headNorm(ownRows(r0, cnt), ln, cnt, C, "paeLogitsLn"), r0, cnt, "paeLogits", "paeInterLogits");\n'
            "      if (SAVE_PAE_LOGITS) { CK(cudaStreamSynchronize(STREAM)); CK(cudaMemcpy(out.paeLogits.data() + r0 * NB, logits, cnt * NB * sizeof(float), cudaMemcpyDeviceToHost)); }\n"
            "      expectationK<<<blocks(cnt), 256, 0, STREAM>>>(logits, pae + r0, pairMask + r0, cnt, NB, dCentres, 0, 1.f, tmTerm + r0, dPerBin);\n"
            "      tmChainK<<<blocks(cnt), 256, 0, STREAM>>>(logits, tmChain + r0, cnt, r0, n, NB, ct.chainOf, ct.nc, ct.tables);\n"
            "    }",
            "af3 chunked paeLogits capture",
        )
        csrc = _replace_once(
            csrc,
            '    project(headNorm(pair, ln, pairs, C, "paeLogitsLn"), "paeLogits", "paeInterLogits");\n'
            "    expectationK<<<blocks(pairs), 256, 0, STREAM>>>(logits, pae, pairMask, pairs, NB, dCentres, 0, 1.f, tmTerm, dPerBin);",
            '    project(headNorm(pair, ln, pairs, C, "paeLogitsLn"), "paeLogits", "paeInterLogits");\n'
            "    if (SAVE_PAE_LOGITS) {\n"
            "      out.paeLogits.resize(pairs * NB); out.paeBins = NB;\n"
            "      CK(cudaMemcpyAsync(out.paeLogits.data(), logits, pairs * NB * sizeof(float), cudaMemcpyDeviceToHost, STREAM));\n"
            "    }\n"
            "    expectationK<<<blocks(pairs), 256, 0, STREAM>>>(logits, pae, pairMask, pairs, NB, dCentres, 0, 1.f, tmTerm, dPerBin);",
            "af3 dense paeLogits capture",
        )
        conf_path.write_text(csrc)

    # 2. af3/src/structural.cuh (OpenDDE confidence head)
    st_path = root / "af3/src/structural.cuh"
    ssrc = st_path.read_text()
    if "paeLogits" not in ssrc:
        ssrc = _replace_once(
            ssrc,
            "struct DdeConfidence { std::vector<float> plddt, pae, pde, tmTerm, tmChain; };",
            "struct DdeConfidence { std::vector<float> plddt, pae, pde, tmTerm, tmChain, paeLogits; int paeBins = 0; };",
            "ddeConfidence struct",
        )
        ssrc = _replace_once(
            ssrc,
            '    layerNorm2<float, float>(pair + p0 * C, ln, rows, C, P + "paeLnScale", P + "paeLnOffset");\n'
            '    linear<float, float>(ln, logits, rows, C, paeBins, P + "pae");',
            '    layerNorm2<float, float>(pair + p0 * C, ln, rows, C, P + "paeLnScale", P + "paeLnOffset");\n'
            '    linear<float, float>(ln, logits, rows, C, paeBins, P + "pae");\n'
            "    if (SAVE_PAE_LOGITS) {\n"
            "      if (out.paeLogits.empty()) { out.paeLogits.resize(pairs * paeBins); out.paeBins = paeBins; }\n"
            "      CK(cudaStreamSynchronize(STREAM));\n"
            "      CK(cudaMemcpy(out.paeLogits.data() + p0 * paeBins, logits, rows * paeBins * sizeof(float), cudaMemcpyDeviceToHost));\n"
            "    }",
            "ddeConfidence paeLogits capture",
        )
        st_path.write_text(ssrc)

    # 3. af3/src/af3.cu
    af3_path = root / "af3/src/af3.cu"
    src = af3_path.read_text()
    if "--load-embeddings=" not in src:
        src = _replace_once(
            src,
            "static int foldMain(int argc, char** argv) {",
            READ_NPY_HELPER + "\nstatic int foldMain(int argc, char** argv) {",
            "af3 readNpy helper",
        )
        src = _replace_once(
            src,
            "  bool af3Defaults = false, modelDefaults = false, saveEmbeddings = false, saveDistogram = false;",
            "  bool af3Defaults = false, modelDefaults = false, saveEmbeddings = false, saveDistogram = false;\n"
            "  bool trunkOnly = false; int cleanupRecycles = 0; std::string loadEmbeddings;",
            "af3 flag declarations",
        )
        src = _replace_once(
            src,
            '    else if (!strcmp(argv[i], "--save-distogram")) saveDistogram = true;',
            '    else if (!strcmp(argv[i], "--save-distogram")) saveDistogram = true;\n'
            '    else if (!strcmp(argv[i], "--save-pae-logits")) SAVE_PAE_LOGITS = true;\n'
            '    else if (!strcmp(argv[i], "--trunk-only")) trunkOnly = true;\n'
            '    else if (!strncmp(argv[i], "--load-embeddings=", 18)) loadEmbeddings = argv[i] + 18;\n'
            '    else if (!strncmp(argv[i], "--cleanup-recycles=", 19)) cleanupRecycles = atoi(argv[i] + 19);',
            "af3 cli flags",
        )
        src = _replace_once(
            src,
            "    bool recycledEagerly = false, graphRefused = false;     // (a capture is sized by an eager recycle pass before it)\n"
            "    for (int pass = 0; pass <= lastPass; ++pass) {",
            "    bool recycledEagerly = false, graphRefused = false;     // (a capture is sized by an eager recycle pass before it)\n"
            "    if (!loadEmbeddings.empty()) {\n"
            '      std::vector<float> hS = readNpyF32(loadEmbeddings + "_single_embeddings.npy", (size_t)t.n * t.Cs);\n'
            '      std::vector<float> hP = readNpyF32(loadEmbeddings + "_pair_embeddings.npy", pairs * t.C);\n'
            "      t.mcOn = false;\n"
            "      if (cleanupRecycles <= 0) {\n"
            "        if (t.p16) pairToF32(t);\n"
            "        CK(cudaMemcpyAsync(t.single, hS.data(), hS.size() * 4, cudaMemcpyHostToDevice, STREAM));\n"
            "        CK(cudaMemcpyAsync(t.pair, hP.data(), hP.size() * 4, cudaMemcpyHostToDevice, STREAM));\n"
            "        passesRun = 0;\n"
            "      } else {\n"
            "        CK(cudaMemcpyAsync(t.prevSingle, hS.data(), hS.size() * 4, cudaMemcpyHostToDevice, STREAM));\n"
            "        float* dstP = t.inPlaceRecycle ? t.pair : t.prevPair;\n"
            "        if (t.p16) {\n"
            '          float* tmpP = scratch<float>("load.pairf32", hP.size());\n'
            "          CK(cudaMemcpyAsync(tmpP, hP.data(), hP.size() * 4, cudaMemcpyHostToDevice, STREAM));\n"
            "          toBf16K<<<blocks(hP.size()), 256, 0, STREAM>>>(tmpP, reinterpret_cast<__nv_bfloat16*>(dstP), hP.size());\n"
            '          releaseScratch({ "load.pairf32" });\n'
            "        } else {\n"
            "          CK(cudaMemcpyAsync(dstP, hP.data(), hP.size() * 4, cudaMemcpyHostToDevice, STREAM));\n"
            "        }\n"
            "        passesRun = cleanupRecycles;\n"
            "        for (int r = 0; r < cleanupRecycles; ++r) {\n"
            "          t.pass = r + 1;\n"
            "          drawMsa(t);\n"
            "          if (r > 0) {\n"
            "            if (!t.inPlaceRecycle)\n"
            "              CK(cudaMemcpyAsync(t.prevPair, t.pair, pairs * t.C * (t.p16 ? 2 : 4), cudaMemcpyDeviceToDevice, STREAM));\n"
            "            CK(cudaMemcpyAsync(t.prevSingle, t.single, (size_t)t.n * t.Cs * 4, cudaMemcpyDeviceToDevice, STREAM));\n"
            "          }\n"
            "          if (fast) runTrunk<half>(t, none); else runTrunk<float>(t, none);\n"
            "        }\n"
            "      }\n"
            "    } else for (int pass = 0; pass <= lastPass; ++pass) {",
            "af3 load embeddings branch",
        )
        src = _replace_once(
            src,
            '    const bool needContact = out != "/dev/null";',
            '    const bool needContact = out != "/dev/null" && !trunkOnly;',
            "af3 skip contact on trunk-only",
        )
        src = _replace_once(
            src,
            '        writeNpy(base + "_distogram.npy", p, { n, n, (size_t)bins });\n'
            "      }\n"
            "    }",
            '        writeNpy(base + "_distogram.npy", p, { n, n, (size_t)bins });\n'
            "      }\n"
            "    }\n"
            "    if (trunkOnly) {\n"
            "      CK(cudaDeviceSynchronize());\n"
            "      double tOnlyMs = ms(f0, clock());\n"
            '      printf("trunk-only: %.1f ms (%d passes) -> %s\\n", tOnlyMs, passesRun, out.c_str());\n'
            "      releaseScratch();\n"
            "      CHIRALITY = Chirality{};\n"
            "      return 0;\n"
            "    }",
            "af3 trunk-only return",
        )
        src = _replace_once(
            src,
            "        ck.plddt = std::move(dc.plddt);\n"
            "        ck.pae = std::move(dc.pae); ck.pde = std::move(dc.pde);",
            "        ck.plddt = std::move(dc.plddt);\n"
            "        ck.pae = std::move(dc.pae); ck.pde = std::move(dc.pde);\n"
            "        ck.paeLogits = std::move(dc.paeLogits); ck.paeBins = dc.paeBins;",
            "af3 copy dde paeLogits",
        )
        src = _replace_once(
            src,
            '        if (dp->path != "/dev/null")\n'
            "          writeConfidences(dp->path, order, n, dense, dp->ck.plddt, dp->ck.pae, dp->ck.tmTerm, contact, dp->ck.ptm,\n"
            "                           dp->ck.iptm, dp->score, dp->ck.meanPlddt, dp->ss.clash, dp->ss.disordered);",
            '        if (dp->path != "/dev/null") {\n'
            "          writeConfidences(dp->path, order, n, dense, dp->ck.plddt, dp->ck.pae, dp->ck.tmTerm, contact, dp->ck.ptm,\n"
            "                           dp->ck.iptm, dp->score, dp->ck.meanPlddt, dp->ss.clash, dp->ss.disordered);\n"
            "          if (SAVE_PAE_LOGITS && !dp->ck.paeLogits.empty()) {\n"
            '            std::string b = dp->path.size() > 4 && (dp->path.substr(dp->path.size() - 4) == ".pdb" || dp->path.substr(dp->path.size() - 4) == ".cif") ? dp->path.substr(0, dp->path.size() - 4) : dp->path;\n'
            '            writeNpy(b + "_pae_logits.npy", dp->ck.paeLogits, { (size_t)n, (size_t)n, (size_t)dp->ck.paeBins });\n'
            "          }\n"
            "        }",
            "af3 write per-sample pae logits",
        )
        src = _replace_once(
            src,
            '    if (out != "/dev/null") writeConfidences(out, order, t.n, dense, conf.plddt, conf.pae, conf.tmTerm, bestContact, conf.ptm,\n'
            "                                             conf.iptm, bestScore, conf.meanPlddt, bestSS.clash, bestSS.disordered);",
            '    if (out != "/dev/null") {\n'
            "      writeConfidences(out, order, t.n, dense, conf.plddt, conf.pae, conf.tmTerm, bestContact, conf.ptm,\n"
            "                       conf.iptm, bestScore, conf.meanPlddt, bestSS.clash, bestSS.disordered);\n"
            "      if (SAVE_PAE_LOGITS && !conf.paeLogits.empty()) {\n"
            '        std::string b = out.size() > 4 && (out.substr(out.size() - 4) == ".pdb" || out.substr(out.size() - 4) == ".cif") ? out.substr(0, out.size() - 4) : out;\n'
            '        writeNpy(b + "_pae_logits.npy", conf.paeLogits, { (size_t)t.n, (size_t)t.n, (size_t)conf.paeBins });\n'
            "      }\n"
            "    }",
            "af3 write best pae logits",
        )
        src = _replace_once(
            src,
            "    const bool embeddings0 = saveEmbeddings, distogram0 = saveDistogram, secondOrder0 = CHAI_SECOND_ORDER;",
            "    const bool embeddings0 = saveEmbeddings, distogram0 = saveDistogram, secondOrder0 = CHAI_SECOND_ORDER;\n"
            "    const bool trunkOnly0 = trunkOnly, savePae0 = SAVE_PAE_LOGITS; const int cleanupRecycles0 = cleanupRecycles; const std::string loadEmbeddings0 = loadEmbeddings;",
            "af3 serve save defaults",
        )
        src = _replace_once(
            src,
            "      saveEmbeddings = embeddings0; saveDistogram = distogram0; CHAI_SECOND_ORDER = secondOrder0;",
            "      saveEmbeddings = embeddings0; saveDistogram = distogram0; CHAI_SECOND_ORDER = secondOrder0;\n"
            "      trunkOnly = trunkOnly0; SAVE_PAE_LOGITS = savePae0; cleanupRecycles = cleanupRecycles0; loadEmbeddings = loadEmbeddings0;",
            "af3 serve reset defaults",
        )
        src = _replace_once(
            src,
            '        else if (f == "--save-distogram") saveDistogram = true;',
            '        else if (f == "--save-distogram") saveDistogram = true;\n'
            '        else if (f == "--save-pae-logits") SAVE_PAE_LOGITS = true;\n'
            '        else if (f == "--trunk-only") trunkOnly = true;\n'
            '        else if (!f.compare(0, 18, "--load-embeddings=")) loadEmbeddings = f.substr(18);\n'
            '        else if (!f.compare(0, 19, "--cleanup-recycles=")) cleanupRecycles = atoi(f.c_str() + 19);',
            "af3 serve flags",
        )
        af3_path.write_text(src)


def patch_ef2(root: Path) -> None:
    conf_path = root / "ef2/src/confidence.cuh"
    csrc = conf_path.read_text()
    if "EF2_SAVE_PAE_LOGITS" not in csrc:
        csrc = _replace_once(
            csrc,
            "struct Confidence { std::vector<float> plddtAtom, plddtToken, pae, atomMask; std::vector<double> tmChainRows; std::vector<int> atomToken; double ptm, iptm, meanPlddt; };",
            "inline bool EF2_SAVE_PAE_LOGITS = false;\n"
            + EF2_WRITE_NPY_HELPER
            + "\nstruct Confidence { std::vector<float> plddtAtom, plddtToken, pae, atomMask, paeLogits; int paeBins = 0; std::vector<double> tmChainRows; std::vector<int> atomToken; double ptm, iptm, meanPlddt; };",
            "ef2 Confidence struct",
        )
        csrc = _replace_once(
            csrc,
            "  out.pae = download(paeD, P);",
            "  out.pae = download(paeD, P);\n"
            "  if (EF2_SAVE_PAE_LOGITS) { out.paeLogits = download(paeL, P * pb); out.paeBins = pb; }",
            "ef2 paeLogits download",
        )
        csrc = _replace_once(
            csrc,
            '  fprintf(f, "]}\\n");\n  fclose(f);',
            '  fprintf(f, "]}\\n");\n  fclose(f);\n'
            "  if (EF2_SAVE_PAE_LOGITS && !conf.paeLogits.empty())\n"
            '    writeEf2NpyF32(stem + "_pae_logits.npy", conf.paeLogits, (size_t)T, (size_t)T, (size_t)conf.paeBins);',
            "ef2 write pae logits",
        )
        conf_path.write_text(csrc)

    ef2_path = root / "ef2/src/ef2.cu"
    esrc = ef2_path.read_text()
    if "--save-pae-logits" not in esrc:
        esrc = _replace_once(
            esrc,
            '    else if (!strcmp(argv[i], "--profile")) profile = true;',
            '    else if (!strcmp(argv[i], "--profile")) profile = true;\n'
            '    else if (!strcmp(argv[i], "--save-pae-logits")) EF2_SAVE_PAE_LOGITS = true;',
            "ef2 cli flag",
        )
        esrc = _replace_once(
            esrc,
            "    const int window0 = INPUTS_HALF_WINDOW; const std::string draw0 = EF2_MSA_DRAW;\n"
            '    serveJobs(serveDir, "ef2", [&](const std::string& input, const std::vector<std::string>& flags) {\n'
            '      Opts j = o; j.dir = input; j.out = "fold.pdb"; FRAMES_DIR.clear(); INPUTS_HALF_WINDOW = window0; EF2_MSA_DRAW = draw0;',
            "    const int window0 = INPUTS_HALF_WINDOW; const std::string draw0 = EF2_MSA_DRAW; const bool savePae0 = EF2_SAVE_PAE_LOGITS;\n"
            '    serveJobs(serveDir, "ef2", [&](const std::string& input, const std::vector<std::string>& flags) {\n'
            '      Opts j = o; j.dir = input; j.out = "fold.pdb"; FRAMES_DIR.clear(); INPUTS_HALF_WINDOW = window0; EF2_MSA_DRAW = draw0; EF2_SAVE_PAE_LOGITS = savePae0;',
            "ef2 serve reset",
        )
        esrc = _replace_once(
            esrc,
            '        if (!f.compare(0, 6, "--out=")) j.out = f.substr(6);',
            '        if (!f.compare(0, 6, "--out=")) j.out = f.substr(6);\n'
            '        else if (f == "--save-pae-logits") EF2_SAVE_PAE_LOGITS = true;',
            "ef2 serve flag",
        )
        ef2_path.write_text(esrc)


def patch_af2(root: Path) -> None:
    af2_path = root / "af2/src/af2.cu"
    src = af2_path.read_text()
    if "_pair.f32" not in src:
        src = _replace_once(
            src,
            '    FILE* lf = fopen((stem + "_pae_logits.f32").c_str(), "wb");\n'
            "    fwrite(logits.data(), 4, logits.size(), lf);\n"
            "    fclose(lf);",
            '    FILE* lf = fopen((stem + "_pae_logits.f32").c_str(), "wb");\n'
            "    fwrite(logits.data(), 4, logits.size(), lf);\n"
            "    fclose(lf);\n"
            '    if (!M.has("w/distogram_head/half_logits/weights")) {\n'
            "      const std::vector<float> pairHost = download(AF2_P16 ? prevPair : t.pair, pairs * 128);\n"
            '      FILE* pf = fopen((stem + "_pair.f32").c_str(), "wb");\n'
            "      fwrite(pairHost.data(), 4, pairHost.size(), pf);\n"
            "      fclose(pf);\n"
            "    }",
            "af2 raw-confidences pair dump",
        )
        af2_path.write_text(src)


def patch_all(root: Path) -> None:
    patch_af3(root)
    patch_ef2(root)
    patch_af2(root)
    print(f"[colabfold_cuda_patch] Patched af3, ef2, and af2 in {root}")


if __name__ == "__main__":
    patch_all(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/opt/colabfold-cuda"))
