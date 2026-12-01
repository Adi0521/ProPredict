# Row C Study 2 — domain eligibility (step 2.0)

Committed **before** any association is computed: Study 2's primary estimand is a
random-effects prediction interval over domains, so which domains enter it is part of
the pre-registration, not an analysis choice.

Harness: `benchmarks/screen_study2_domains.py`. Pre-registration:
`research_plan/rowC-reliability-generalization.md` Study 2.

## Rule

- >= 300 usable doubles (both singles present, parseable,
  in range, WT letter matching `target_seq` — enforced by `load_assay`)
- `target_seq` in a single gap-free chain of standard residues, assay length <= 80
- **primary stratum:** X-ray diffraction, resolution <= 2.7 A
- **secondary stratum:** solution NMR, model 0 — reported beside the primary, never pooled
- any other method excluded from both strata

## Candidate pool, re-derived from the parquet

- 64 `Tsuboyama_2023` assays in the parquet;
  **45** clear the prescreen (raw two-substitution rows >= 300 (upper bound on usable)).
- Cross-check against the inherited `screen_backbones.TSUBOYAMA` list: **agrees** (45 derived vs 45 inherited).

## Result

- **X-ray stratum (primary): 11 domains**
- **Solution NMR stratum (secondary): 32 domains**

```
dms_id                                     pdb    L   dbl method             res mdl chn frg strat      ok  why not
-------------------------------------------------------------------------------------------------------------------
BCHB_CHLTE_Tsuboyama_2023_2KRU             2KRU  52   677 SOLUTION NMR       n/a  20   1   1 nmr       yes  
CATR_CHLRE_Tsuboyama_2023_2AMI             2AMI  72   553 SOLUTION NMR       n/a  20   1   1 nmr       yes  
CBPA2_HUMAN_Tsuboyama_2023_1O6X            1O6X  72   711 SOLUTION NMR       n/a  20   1   1 nmr       yes  
CBX4_HUMAN_Tsuboyama_2023_2K28             2K28  50  1339 SOLUTION NMR       n/a  20   1   1 nmr       yes  
CSN4_MOUSE_Tsuboyama_2023_1UFM             1UFM  72  1942 SOLUTION NMR       n/a  20   1   1 nmr       yes  
CUE1_YEAST_Tsuboyama_2023_2MYX             2MYX  52   593 SOLUTION NMR       n/a  20   1   1 nmr       yes  
DNJA1_HUMAN_Tsuboyama_2023_2LO1            2LO1  65  1030 SOLUTION NMR       n/a  20   1   1 nmr       yes  
DOCK1_MOUSE_Tsuboyama_2023_2M0Y            2M0Y  66  1647 SOLUTION NMR       n/a  20   1   1 nmr       yes  
FECA_ECOLI_Tsuboyama_2023_2D1U             2D1U  72   655 SOLUTION NMR       n/a  20   1   1 nmr       yes  
ISDH_STAAW_Tsuboyama_2023_2LHR             2LHR  55   996 SOLUTION NMR       n/a  20   1   1 nmr       yes  
MAFG_MOUSE_Tsuboyama_2023_1K1V             1K1V  41   667 SOLUTION NMR       n/a  20   1   1 nmr       yes  
MBD11_ARATH_Tsuboyama_2023_6ACV            6ACV  66   925 SOLUTION NMR       n/a  20   1   1 nmr       yes  
MYO3_YEAST_Tsuboyama_2023_2BTT             2BTT  61  2253 SOLUTION NMR       n/a  20   1   1 nmr       yes  
NKX31_HUMAN_Tsuboyama_2023_2L9R            2L9R  61  1333 SOLUTION NMR       n/a  20   1   1 nmr       yes  
NUSA_ECOLI_Tsuboyama_2023_1WCL             1WCL  69   722 SOLUTION NMR       n/a  19   1   1 nmr       yes  
NUSG_MYCTU_Tsuboyama_2023_2MI6             2MI6  55   361 SOLUTION NMR       n/a  10   1   1 nmr       yes  
OBSCN_HUMAN_Tsuboyama_2023_1V1C            1V1C  65  1982 SOLUTION NMR       n/a  20   1   1 nmr       yes  
ODP2_GEOSE_Tsuboyama_2023_1W4G             1W4G  44   451 SOLUTION NMR       n/a  20   1   1 nmr       yes  
PITX2_HUMAN_Tsuboyama_2023_2L7M            2L7M  52   861 SOLUTION NMR       n/a  20   1   1 nmr       yes  
POLG_PESV_Tsuboyama_2023_2MXD              2MXD  53  4134 SOLUTION NMR       n/a  20   1   1 nmr       yes  
PR40A_HUMAN_Tsuboyama_2023_1UZC            1UZC  63   851 SOLUTION NMR       n/a  23   1   1 nmr       yes  
PSAE_PICP2_Tsuboyama_2023_1PSE             1PSE  68   360 SOLUTION NMR       n/a  10   1   1 nmr       yes  
RBP1_HUMAN_Tsuboyama_2023_2KWH             2KWH  52   357 SOLUTION NMR       n/a  50   1   1 nmr       yes  
RFAH_ECOLI_Tsuboyama_2023_2LCL             2LCL  55   357 SOLUTION NMR       n/a  20   1   1 nmr       yes  
RL20_AQUAE_Tsuboyama_2023_1GYZ             1GYZ  59   340 SOLUTION NMR       n/a  20   1   1 nmr       yes  
SDA_BACSU_Tsuboyama_2023_1PV0              1PV0  44  1936 SOLUTION NMR       n/a  25   1   1 nmr       yes  
SPG2_STRSG_Tsuboyama_2023_5UBS             5UBS  56   394 SOLUTION NMR       n/a  10   1   1 nmr       yes  
SR43C_ARATH_Tsuboyama_2023_2N88            2N88  48   694 SOLUTION NMR       n/a   9   1   1 nmr       yes  
TCRG1_MOUSE_Tsuboyama_2023_1E0L            1E0L  37   431 SOLUTION NMR       n/a  10   1   1 nmr       yes  
THO1_YEAST_Tsuboyama_2023_2WQG             2WQG  41   598 SOLUTION NMR       n/a  25   1   1 nmr       yes  
YAIA_ECOLI_Tsuboyama_2023_2KVT             2KVT  52   918 SOLUTION NMR       n/a  20   1   1 nmr       yes  
YNZC_BACSU_Tsuboyama_2023_2JVD             2JVD  39  1563 SOLUTION NMR       n/a  20   1   1 nmr       yes  
AMFR_HUMAN_Tsuboyama_2023_4G3O             4G3O  47  2103 X-RAY DIFFRACTIO  1.60   1   1   1 xray      yes  
BBC1_YEAST_Tsuboyama_2023_1TG0             1TG0  64   896 X-RAY DIFFRACTIO  0.97   1   1   1 xray      yes  
EPHB2_HUMAN_Tsuboyama_2023_1F0M            1F0M  66   721 X-RAY DIFFRACTIO  2.20   1   1   1 xray      yes  
HECD1_HUMAN_Tsuboyama_2023_3DKM            3DKM  72  4288 X-RAY DIFFRACTIO  1.60   1   1   1 xray      yes  
RCRO_LAMBD_Tsuboyama_2023_1ORC             1ORC  63  1083 X-RAY DIFFRACTIO  1.54   1   1   1 xray      yes  
SPA_STAAU_Tsuboyama_2023_1LP1              1LP1  55  1070 X-RAY DIFFRACTIO  2.30   1   2   1 xray      yes  
SPTN1_CHICK_Tsuboyama_2023_1TUD            1TUD  60  2068 X-RAY DIFFRACTIO  1.77   1   1   1 xray      yes  
TNKS2_HUMAN_Tsuboyama_2023_5JRT            5JRT  59   361 X-RAY DIFFRACTIO  1.53   1   1   1 xray      yes  
UBE4B_HUMAN_Tsuboyama_2023_3L1X            3L1X  69  2370 X-RAY DIFFRACTIO  2.60   1   1   1 xray      yes  
UBR5_HUMAN_Tsuboyama_2023_1I2T             1I2T  58   359 X-RAY DIFFRACTIO  1.04   1   1   1 xray      yes  
VILI_CHICK_Tsuboyama_2023_1YU5             1YU5  65  1305 X-RAY DIFFRACTIO  1.40   1   1   1 xray      yes  
SRBS1_HUMAN_Tsuboyama_2023_2O2W            2O2W  67   335 POWDER DIFFRACTI   n/a   1   1   1 excluded_method  no  method=POWDER DIFFRACTION is neither X-ray nor solution NMR
RPC1_BP434_Tsuboyama_2023_1R69             1R69  61   279 X-RAY DIFFRACTIO  2.00   1   1   1 xray       no  only 279 usable doubles (< 300)
```

## Eligible domains

**X-ray:**

- `AMFR_HUMAN_Tsuboyama_2023_4G3O` — 4G3O, L=47, 2103 doubles, 1.60 A
- `BBC1_YEAST_Tsuboyama_2023_1TG0` — 1TG0, L=64, 896 doubles, 0.97 A
- `EPHB2_HUMAN_Tsuboyama_2023_1F0M` — 1F0M, L=66, 721 doubles, 2.20 A
- `HECD1_HUMAN_Tsuboyama_2023_3DKM` — 3DKM, L=72, 4288 doubles, 1.60 A
- `RCRO_LAMBD_Tsuboyama_2023_1ORC` — 1ORC, L=63, 1083 doubles, 1.54 A
- `SPA_STAAU_Tsuboyama_2023_1LP1` — 1LP1, L=55, 1070 doubles, 2.30 A
- `SPTN1_CHICK_Tsuboyama_2023_1TUD` — 1TUD, L=60, 2068 doubles, 1.77 A
- `TNKS2_HUMAN_Tsuboyama_2023_5JRT` — 5JRT, L=59, 361 doubles, 1.53 A
- `UBE4B_HUMAN_Tsuboyama_2023_3L1X` — 3L1X, L=69, 2370 doubles, 2.60 A
- `UBR5_HUMAN_Tsuboyama_2023_1I2T` — 1I2T, L=58, 359 doubles, 1.04 A
- `VILI_CHICK_Tsuboyama_2023_1YU5` — 1YU5, L=65, 1305 doubles, 1.40 A

**Solution NMR:**

- `BCHB_CHLTE_Tsuboyama_2023_2KRU` — 2KRU, L=52, 677 doubles, 20 models
- `CATR_CHLRE_Tsuboyama_2023_2AMI` — 2AMI, L=72, 553 doubles, 20 models
- `CBPA2_HUMAN_Tsuboyama_2023_1O6X` — 1O6X, L=72, 711 doubles, 20 models
- `CBX4_HUMAN_Tsuboyama_2023_2K28` — 2K28, L=50, 1339 doubles, 20 models
- `CSN4_MOUSE_Tsuboyama_2023_1UFM` — 1UFM, L=72, 1942 doubles, 20 models
- `CUE1_YEAST_Tsuboyama_2023_2MYX` — 2MYX, L=52, 593 doubles, 20 models
- `DNJA1_HUMAN_Tsuboyama_2023_2LO1` — 2LO1, L=65, 1030 doubles, 20 models
- `DOCK1_MOUSE_Tsuboyama_2023_2M0Y` — 2M0Y, L=66, 1647 doubles, 20 models
- `FECA_ECOLI_Tsuboyama_2023_2D1U` — 2D1U, L=72, 655 doubles, 20 models
- `ISDH_STAAW_Tsuboyama_2023_2LHR` — 2LHR, L=55, 996 doubles, 20 models
- `MAFG_MOUSE_Tsuboyama_2023_1K1V` — 1K1V, L=41, 667 doubles, 20 models
- `MBD11_ARATH_Tsuboyama_2023_6ACV` — 6ACV, L=66, 925 doubles, 20 models
- `MYO3_YEAST_Tsuboyama_2023_2BTT` — 2BTT, L=61, 2253 doubles, 20 models
- `NKX31_HUMAN_Tsuboyama_2023_2L9R` — 2L9R, L=61, 1333 doubles, 20 models
- `NUSA_ECOLI_Tsuboyama_2023_1WCL` — 1WCL, L=69, 722 doubles, 19 models
- `NUSG_MYCTU_Tsuboyama_2023_2MI6` — 2MI6, L=55, 361 doubles, 10 models
- `OBSCN_HUMAN_Tsuboyama_2023_1V1C` — 1V1C, L=65, 1982 doubles, 20 models
- `ODP2_GEOSE_Tsuboyama_2023_1W4G` — 1W4G, L=44, 451 doubles, 20 models
- `PITX2_HUMAN_Tsuboyama_2023_2L7M` — 2L7M, L=52, 861 doubles, 20 models
- `POLG_PESV_Tsuboyama_2023_2MXD` — 2MXD, L=53, 4134 doubles, 20 models
- `PR40A_HUMAN_Tsuboyama_2023_1UZC` — 1UZC, L=63, 851 doubles, 23 models
- `PSAE_PICP2_Tsuboyama_2023_1PSE` — 1PSE, L=68, 360 doubles, 10 models
- `RBP1_HUMAN_Tsuboyama_2023_2KWH` — 2KWH, L=52, 357 doubles, 50 models
- `RFAH_ECOLI_Tsuboyama_2023_2LCL` — 2LCL, L=55, 357 doubles, 20 models
- `RL20_AQUAE_Tsuboyama_2023_1GYZ` — 1GYZ, L=59, 340 doubles, 20 models
- `SDA_BACSU_Tsuboyama_2023_1PV0` — 1PV0, L=44, 1936 doubles, 25 models
- `SPG2_STRSG_Tsuboyama_2023_5UBS` — 5UBS, L=56, 394 doubles, 10 models
- `SR43C_ARATH_Tsuboyama_2023_2N88` — 2N88, L=48, 694 doubles, 9 models
- `TCRG1_MOUSE_Tsuboyama_2023_1E0L` — 1E0L, L=37, 431 doubles, 10 models
- `THO1_YEAST_Tsuboyama_2023_2WQG` — 2WQG, L=41, 598 doubles, 25 models
- `YAIA_ECOLI_Tsuboyama_2023_2KVT` — 2KVT, L=52, 918 doubles, 20 models
- `YNZC_BACSU_Tsuboyama_2023_2JVD` — 2JVD, L=39, 1563 doubles, 20 models
