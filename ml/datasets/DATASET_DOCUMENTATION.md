# AIML-FIS Dataset Engineering & Provenance Documentation

All datasets evaluated below are publicly documented image-forensics benchmarks. No fabricated samples, labels, or ground-truth masks are used anywhere in AIML-FIS.

## Verified Public Dataset Matrix

| Dataset | Official Source | Download Availability | Licensing & Permitted Usage | Formats & Ground-Truth Masks | Manipulation Categories | Known Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CASIA v1.0** | Originally `forensics.idealtest.org` (offline); verified community mask mirror `github.com/namtpham/casia1groundtruth` | Available via academic mirrors & Hugging Face unified benchmarks | Academic / non-commercial research only | JPEG/BMP images; standardized binary masks supplied by community mirrors (original release lacked pixel masks) | Splicing, copy-move | Small (920 forged), heavily compressed JPEGs, relatively clean boundaries; original host offline |
| **CASIA v2.0** | Originally `forensics.idealtest.org` (offline); mask mirror `github.com/namtpham/casia2groundtruth` | Available via GitHub mask mirror, Kaggle, and HF bundles | Academic / non-commercial research only | TIFF, JPEG, BMP (7,491 auth / 5,123 tampered); community binary GT masks | Splicing, copy-move (post-processed) | Occasional mask-image filename mismatches requiring deduplication; some JPEG artifacts correlate with class |
| **Columbia Uncompressed Splicing** | `ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/` | Official portal (direct HTTP often 403/form-gated; check browser download) | Free for non-commercial academic research with DVMM citation | Uncompressed TIFF/BMP (183 auth / 180 spliced, 4 cameras); binary edge/region masks | Splicing (no post-processing) | Small, uncompressed, sharp splices not representative of social-media JPEG re-compression |
| **Columbia Gray** | `ee.columbia.edu/ln/dvmm/downloads/AuthSplicedDataSet/` | Form-gated official portal; mirrored in multi-benchmark bundles | Academic / non-commercial research with DVMM citation | 128×128 grayscale BMP blocks (spliced vs authentic) | Block-level splicing | Grayscale-only small patches; lacks color/CFA cues |
| **COVERAGE** | `github.com/wenbihan/coverage` | Publicly accessible GitHub + OneDrive link | Academic research use with citation (Wen et al., ICIP 2016) | 100 original–forged pairs; TIFF/MAT binary duplicated-region masks | Copy-move (with similar-but-genuine objects) | Very small (200 images); unsuitable alone for training deep models — best as hard benchmark |
| **CoMoFoD** | `vcl.fer.hr/comofod/` | Official portal (manual agreement click) | Academic research use (Tralic et al., ELMAR 2013) | 260 forged sets (small 512×512 & large 3000×2000) + post-processed variants + binary masks | Copy-move (JPEG, blur, noise, color reduction variants) | Copy-move only; repetitive background/source variants risk data leakage if split by file rather than base set |
| **NIST Nimble / MFC (NC2016 / OpenMFC)** | `data.nist.gov/od/id/mds2-2410` & `mfc.nist.gov` | Registration-gated (account + Data Transfer Agreement required) | US Gov Public Service / NIST Data Terms | Multi-format images + provenance JSON + pixel-level binary probe masks | Splicing, copy-move, removal/inpainting, CG/generative | Requires registration & agreement; large multi-GB archives; strict redistribution limits |
| **DEFACTO** | `defactodataset.github.io` | Official portal / Kaggle subsets (`defacto-copymove`) | Dual terms: DEFACTO consortium + underlying MS-COCO terms | 200k+ images derived from MS-COCO + binary masks + JSON graph metadata | Splicing, copy-move, object removal (inpainting), morphing | Derived from COCO (JPEG consistency cues differ from raw camera captures); very large |
| **IMD2020 (Real-Life & Inpainting)** | `staff.utia.cas.cz/novozada/db/` & HF `ThaneJoss/IMD2020` | Publicly accessible (UTIA server may have legacy TLS; HF Parquet mirrors work directly) | Free for research; extended paper CC BY 4.0 | ~2,010 real-world manipulated web images + pristine sources + binary masks; 35k synthetic inpainting set | Real-life manipulation / retouching, splicing, inpainting | Wild web images vary in resolution/re-compression; masks can contain soft anti-aliased edge pixels (values 1–254) |
| **OpenSDID / CocoGlide / COCO Inpaint** | HF `nebula/OpenSDI_test`, `KhangTruong/Tampered-Images-Combined-Dataset-2` | Directly streamable via Hugging Face Hub (ungated) | CC BY-SA 4.0 (combined benchmark card) | Standardized RGB images + single-channel binary masks (`0` real, `255` forged) | Generative AI inpainting & localized edits (SD1.5, SDXL, Flux.1, GLIDE) | Localized synthetic edits; distribution differs from classic Photoshop retouching |

## Active Local Dataset Pipeline in AIML-FIS

AIML-FIS's automated ingestion script (`ml/datasets/download_datasets.py`) pulls real Parquet shards from the ungated, **CC BY-SA 4.0** unified benchmark **`KhangTruong/Tampered-Images-Combined-Dataset-2`**, which aggregates standardized image + pixel-level binary mask pairs across:
- `CASIA_V1` & `CASIA_V2` (Splicing / manipulation)
- `Columbia_Gray` (Splicing)
- `Coverage` (Copy-move forgery)
- `IMD2020` & `IMD2020_RealLife` (Inpainting / real-life manipulation)
- `COCO_Inpaint` (Object removal / inpainting)
- `OpenSDID` (SD1.5, SDXL, Flux.1) & `CocoGlide` (AI-generated alterations)
- `NIST16` (Evaluation subset mirrored inside the benchmark)
- `TGIF2_flux1dev` (Generative splicing)

### Data Leakage Prevention & Hygiene
1. **Exact & Perceptual Deduplication:** SHA-256 content hash + 64-bit difference hash (dHash) removes exact/near-duplicate images prior to splitting.
2. **Source-Group Splitting:** Samples sharing the same originating base-image group ID (derived from dataset prefix + numeric stem) are locked into the same split (`train`, `val`, or `test`).
3. **Held-Out Cross-Dataset Test Set:** Whenever present in ingested shards, an entire unseen benchmark source (e.g., `CASIA_V1` / `Columbia_Gray` / `Coverage`) is reserved strictly for zero-shot cross-dataset evaluation (`cross_test`), never seen during training or hyperparameter selection.
4. **Mask Standardization:** All masks are converted to single-channel binary (`0` = authentic, `255` = manipulated, threshold `> 127`), verifying exact `(H, W)` spatial alignment with their paired image. Real/authentic images strictly verify all-zero masks.
