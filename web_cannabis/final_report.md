# Web cannabis: verdicts -> training data

Verdict files read: 150 of 150 expected; photos with a usable verdict: 1499 of 1500.

Options: --cluster keep --partial islands.

## Categories

| category | photos | boxes |
|---|---|---|
| train full positives | 56 | 1584 |
| train island positives | 148 | 4714 |
| train negatives | 697 | 0 |
| held-out positives, complete truth | 10 | 311 |
| held-out positives, partial truth | 16 | 523 |
| held-out negatives | 126 | 0 |

Full positive = coverage complete, or most with missed regions given (uncertain areas greyed). Island positive = coverage partial, or most without missed regions: everything is grey except a window round each kept box (pad 35% of the box's longer side, at least 12 px).

Island positives: visible (non-grey) share of the image: median 2.1%, min 0.51%, max 27.2%.

## Photos per decision

| decision | photos |
|---|---|
| train positive | 204 |
| train negative | 697 |
| held out positive | 26 |
| held out negative | 126 |
| skipped | 446 |

Photo verdicts given by the reviewers: female_or_no_sacs 805, male_sacs_visible 429, not_cannabis_or_unusable 21, unclear 244

Files written: held-out linked 152, train greyed 56, train islands 148, train linked 697

By source tier:

| tier | train pos | train neg | held pos | held neg | skipped |
|---|---|---|---|---|---|
| budding | 12 | 48 | 2 | 11 | 49 |
| commons | 4 | 1 | 1 | 0 | 3 |
| flowering | 55 | 129 | 9 | 22 | 100 |
| male | 112 | 24 | 14 | 4 | 106 |
| other | 21 | 495 | 0 | 89 | 188 |

## Boxes kept

- training positives: 6298 boxes on 204 photos
- of these, 1054 carry the reviewer note `cluster` (one box over 2-3 sacs)
- duplicates merged (IoU > 0.6): 0
- real_sac boxes that enclosed other kept boxes and were greyed instead of kept (clump boxes): 602
- real_sac boxes dropped because they lie inside one larger kept box: 105
- held-out positives: 834 boxes on 26 photos
- coverage tag of training positives: partial 139, most 60, complete 5 (`missing` is treated as `most`)

## Box size (longer side, px, at the training-copy scale)

| px | boxes |
|---|---|
| 0-8 | 0 |
| 8-16 | 110 |
| 16-32 | 1783 |
| 32-64 | 3037 |
| 64-128 | 1094 |
| 128-256 | 265 |
| 256-... | 9 |

median 40 px, 5th-95th percentile 19-121 px

## Greyed area (training positives)

- photos with any grey: 56 of 56
- grey regions by origin: unreviewed box 5571, unclear box 2111, cluster box 602, missed region 582
- share of the image greyed, among those: median 4.8%, mean 7.9%, 90th percentile 16.4%, max 34.5%
- photos by greyed share: 0%-5%: 29, 5%-15%: 18, 15%-30%: 7, 30%-45%: 2

## Skipped photos (446)

| reason | photos |
|---|---|
| photo verdict unclear | 244 |
| islands: visible area  the image (< 0.5%) | 135 |
| male sacs visible but no real_sac box (no labels) | 57 |
| unreviewed (> 60%) | 4 |
| NoDerivatives licence: photo would have to be greyed | 2 |
| inconsistent: verdict not_cannabis_or_unusable but  box(es) | 2 |
| coverage=none | 1 |
| unusable image | 1 |

| photo | verdict file | reason |
|---|---|---|
| commons_151276109 | batch_001_a.csv | male sacs visible but no real_sac box (no labels) |
| commons_25569761 | batch_001_a.csv | islands: visible area 0.42% of the image (< 0.5%) |
| commons_26057368 | batch_001_a.csv | islands: visible area 0.26% of the image (< 0.5%) |
| inat_113504345 | batch_028_b.csv | islands: visible area 0.26% of the image (< 0.5%) |
| inat_113504401 | batch_028_b.csv | islands: visible area 0.10% of the image (< 0.5%) |
| inat_12485748 | batch_036_a.csv | photo verdict unclear |
| inat_144262912 | batch_012_a.csv | islands: visible area 0.02% of the image (< 0.5%) |
| inat_145188350 | batch_012_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_145188405 | batch_012_a.csv | islands: visible area 0.18% of the image (< 0.5%) |
| inat_145188537 | batch_012_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_150485065 | batch_011_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_150485406 | batch_012_a.csv | islands: visible area 0.06% of the image (< 0.5%) |
| inat_151543402 | batch_028_a.csv | photo verdict unclear |
| inat_151798586 | batch_028_a.csv | photo verdict unclear |
| inat_154619875 | batch_011_b.csv | photo verdict unclear |
| inat_157174285 | batch_027_b.csv | photo verdict unclear |
| inat_162410557 | batch_011_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_1674902 | batch_014_a.csv | islands: visible area 0.18% of the image (< 0.5%) |
| inat_167531862 | batch_027_b.csv | photo verdict unclear |
| inat_168062312 | batch_027_a.csv | photo verdict unclear |
| inat_168064645 | batch_035_a.csv | photo verdict unclear |
| inat_168089774 | batch_011_a.csv | islands: visible area 0.12% of the image (< 0.5%) |
| inat_169180226 | batch_011_a.csv | photo verdict unclear |
| inat_169594562 | batch_027_a.csv | islands: visible area 0.36% of the image (< 0.5%) |
| inat_169722467 | batch_027_a.csv | photo verdict unclear |
| inat_170126345 | batch_011_a.csv | islands: visible area 0.46% of the image (< 0.5%) |
| inat_170990006 | batch_011_a.csv | islands: visible area 0.05% of the image (< 0.5%) |
| inat_171055906 | batch_026_b.csv | photo verdict unclear |
| inat_171648540 | batch_026_a.csv | islands: visible area 0.16% of the image (< 0.5%) |
| inat_172143617 | batch_026_a.csv | photo verdict unclear |
| inat_172275672 | batch_011_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_172876110 | batch_011_a.csv | islands: visible area 0.20% of the image (< 0.5%) |
| inat_174117207 | batch_026_a.csv | photo verdict unclear |
| inat_175127127 | batch_026_a.csv | islands: visible area 0.34% of the image (< 0.5%) |
| inat_175492396 | batch_025_b.csv | islands: visible area 0.01% of the image (< 0.5%) |
| inat_179502834 | batch_025_b.csv | photo verdict unclear |
| inat_179503447 | batch_025_b.csv | photo verdict unclear |
| inat_179583549 | batch_010_b.csv | photo verdict unclear |
| inat_181465427 | batch_025_b.csv | photo verdict unclear |
| inat_183271328 | batch_010_b.csv | islands: visible area 0.10% of the image (< 0.5%) |
| inat_184309408 | batch_010_b.csv | islands: visible area 0.01% of the image (< 0.5%) |
| inat_184309415 | batch_010_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_184309420 | batch_010_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_185983162 | batch_010_a.csv | islands: visible area 0.18% of the image (< 0.5%) |
| inat_185983199 | batch_010_a.csv | islands: visible area 0.37% of the image (< 0.5%) |
| inat_190562451 | batch_010_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_190562471 | batch_010_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_190562496 | batch_010_a.csv | islands: visible area 0.44% of the image (< 0.5%) |
| inat_195347367 | batch_009_b.csv | photo verdict unclear |
| inat_195347372 | batch_010_a.csv | photo verdict unclear |
| inat_195347377 | batch_010_a.csv | photo verdict unclear |
| inat_195347380 | batch_010_a.csv | photo verdict unclear |
| inat_21069930 | batch_013_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_21107148 | batch_013_b.csv | islands: visible area 0.25% of the image (< 0.5%) |
| inat_213826045 | batch_009_b.csv | photo verdict unclear |
| inat_214294514 | batch_034_b.csv | photo verdict unclear |
| inat_218774433 | batch_009_b.csv | photo verdict unclear |
| inat_221882594 | batch_025_a.csv | islands: visible area 0.12% of the image (< 0.5%) |
| inat_221882614 | batch_025_a.csv | islands: visible area 0.40% of the image (< 0.5%) |
| inat_221882650 | batch_025_a.csv | islands: visible area 0.18% of the image (< 0.5%) |
| inat_222025162 | batch_025_a.csv | 148/218 boxes unreviewed (> 60%) |
| inat_223232424 | batch_025_a.csv | islands: visible area 0.21% of the image (< 0.5%) |
| inat_223232523 | batch_009_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_223232717 | batch_025_a.csv | islands: visible area 0.13% of the image (< 0.5%) |
| inat_223403366 | batch_009_a.csv | islands: visible area 0.05% of the image (< 0.5%) |
| inat_223403674 | batch_009_a.csv | islands: visible area 0.23% of the image (< 0.5%) |
| inat_223403694 | batch_009_a.csv | islands: visible area 0.03% of the image (< 0.5%) |
| inat_223403713 | batch_009_a.csv | photo verdict unclear |
| inat_224865729 | batch_008_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_2249652 | batch_014_a.csv | islands: visible area 0.10% of the image (< 0.5%) |
| inat_229850667 | batch_024_b.csv | photo verdict unclear |
| inat_229850684 | batch_024_b.csv | photo verdict unclear |
| inat_230781575 | batch_024_b.csv | islands: visible area 0.13% of the image (< 0.5%) |
| inat_233437040 | batch_008_b.csv | NoDerivatives licence: photo would have to be greyed |
| inat_233437058 | batch_008_b.csv | NoDerivatives licence: photo would have to be greyed |
| inat_234130560 | batch_024_b.csv | islands: visible area 0.13% of the image (< 0.5%) |
| inat_234330500 | batch_024_b.csv | photo verdict unclear |
| inat_245156285 | batch_034_b.csv | inconsistent: verdict not_cannabis_or_unusable but 4 real_sac box(es) |
| inat_245156302 | batch_034_b.csv | inconsistent: verdict not_cannabis_or_unusable but 8 real_sac box(es) |
| inat_260128048 | batch_025_a.csv | photo verdict unclear |
| inat_267298252 | batch_008_a.csv | islands: visible area 0.07% of the image (< 0.5%) |
| inat_285506213 | batch_008_a.csv | islands: visible area 0.34% of the image (< 0.5%) |
| inat_289009383 | batch_024_a.csv | photo verdict unclear |
| inat_289023127 | batch_024_a.csv | islands: visible area 0.43% of the image (< 0.5%) |
| inat_289590876 | batch_024_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_289655943 | batch_008_a.csv | islands: visible area 0.16% of the image (< 0.5%) |
| inat_292813907 | batch_034_b.csv | photo verdict unclear |
| inat_294274200 | batch_008_a.csv | islands: visible area 0.02% of the image (< 0.5%) |
| inat_294274220 | batch_008_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_295117409 | batch_024_a.csv | islands: visible area 0.06% of the image (< 0.5%) |
| inat_295117535 | batch_024_a.csv | 155/225 boxes unreviewed (> 60%) |
| inat_295296141 | batch_007_b.csv | islands: visible area 0.06% of the image (< 0.5%) |
| inat_295296164 | batch_008_a.csv | islands: visible area 0.33% of the image (< 0.5%) |
| inat_297406168 | batch_023_b.csv | photo verdict unclear |
| inat_299056586 | batch_023_b.csv | photo verdict unclear |
| inat_299056595 | batch_023_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_300902950 | batch_034_b.csv | photo verdict unclear |
| inat_301668830 | batch_007_b.csv | islands: visible area 0.49% of the image (< 0.5%) |
| inat_302374535 | batch_023_a.csv | islands: visible area 0.14% of the image (< 0.5%) |
| inat_302374620 | batch_023_b.csv | islands: visible area 0.01% of the image (< 0.5%) |
| inat_303328490 | batch_023_a.csv | photo verdict unclear |
| inat_305527770 | batch_023_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_306367992 | batch_023_a.csv | islands: visible area 0.03% of the image (< 0.5%) |
| inat_306368516 | batch_007_b.csv | islands: visible area 0.27% of the image (< 0.5%) |
| inat_306368541 | batch_007_b.csv | islands: visible area 0.39% of the image (< 0.5%) |
| inat_306369171 | batch_023_a.csv | photo verdict unclear |
| inat_309517951 | batch_007_a.csv | photo verdict unclear |
| inat_309599561 | batch_007_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_310535358 | batch_022_b.csv | islands: visible area 0.11% of the image (< 0.5%) |
| inat_310535411 | batch_022_b.csv | islands: visible area 0.01% of the image (< 0.5%) |
| inat_31149092 | batch_013_b.csv | islands: visible area 0.03% of the image (< 0.5%) |
| inat_311833450 | batch_007_a.csv | islands: visible area 0.22% of the image (< 0.5%) |
| inat_31373124 | batch_029_b.csv | photo verdict unclear |
| inat_31373134 | batch_030_a.csv | photo verdict unclear |
| inat_31373136 | batch_030_a.csv | photo verdict unclear |
| inat_315616854 | batch_034_a.csv | photo verdict unclear |
| inat_315812901 | batch_034_a.csv | photo verdict unclear |
| inat_316158168 | batch_007_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_316289787 | batch_022_b.csv | photo verdict unclear |
| inat_317084506 | batch_034_a.csv | photo verdict unclear |
| inat_317330295 | batch_022_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_317419689 | batch_022_a.csv | photo verdict unclear |
| inat_317499556 | batch_006_b.csv | islands: visible area 0.18% of the image (< 0.5%) |
| inat_317499568 | batch_007_a.csv | photo verdict unclear |
| inat_317871403 | batch_033_b.csv | photo verdict unclear |
| inat_317871463 | batch_033_b.csv | photo verdict unclear |
| inat_319875089 | batch_022_a.csv | photo verdict unclear |
| inat_319875118 | batch_022_a.csv | photo verdict unclear |
| inat_322146873 | batch_033_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_323132721 | batch_006_b.csv | islands: visible area 0.35% of the image (< 0.5%) |
| inat_325137447 | batch_021_b.csv | photo verdict unclear |
| inat_328455614 | batch_033_b.csv | photo verdict unclear |
| inat_34275195 | batch_013_b.csv | islands: visible area 0.25% of the image (< 0.5%) |
| inat_34819791 | batch_029_b.csv | photo verdict unclear |
| inat_359298115 | batch_006_a.csv | photo verdict unclear |
| inat_359304857 | batch_006_b.csv | islands: visible area 0.01% of the image (< 0.5%) |
| inat_361208044 | batch_006_a.csv | islands: visible area 0.43% of the image (< 0.5%) |
| inat_389366224 | batch_033_a.csv | photo verdict unclear |
| inat_389466418 | batch_033_a.csv | islands: visible area 0.39% of the image (< 0.5%) |
| inat_391467662 | batch_006_a.csv | islands: visible area 0.05% of the image (< 0.5%) |
| inat_393154797 | batch_021_a.csv | islands: visible area 0.06% of the image (< 0.5%) |
| inat_394761154 | batch_033_a.csv | islands: visible area 0.23% of the image (< 0.5%) |
| inat_396393483 | batch_006_a.csv | photo verdict unclear |
| inat_396393501 | batch_006_a.csv | photo verdict unclear |
| inat_396803 | batch_014_a.csv | islands: visible area 0.10% of the image (< 0.5%) |
| inat_400608293 | batch_021_a.csv | islands: visible area 0.46% of the image (< 0.5%) |
| inat_402909177 | batch_005_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_406836219 | batch_005_b.csv | islands: visible area 0.07% of the image (< 0.5%) |
| inat_409181779 | batch_020_b.csv | islands: visible area 0.48% of the image (< 0.5%) |
| inat_409264761 | batch_020_b.csv | islands: visible area 0.41% of the image (< 0.5%) |
| inat_409828949 | batch_005_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_417478092 | batch_005_a.csv | coverage=none |
| inat_417478283 | batch_005_a.csv | 128/198 boxes unreviewed (> 60%) |
| inat_418640773 | batch_005_a.csv | photo verdict unclear |
| inat_423395030 | batch_020_b.csv | photo verdict unclear |
| inat_423395158 | batch_020_b.csv | photo verdict unclear |
| inat_423395270 | batch_020_b.csv | photo verdict unclear |
| inat_428325820 | batch_020_a.csv | photo verdict unclear |
| inat_431201732 | batch_033_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_432912978 | batch_020_a.csv | photo verdict unclear |
| inat_43302713 | batch_029_b.csv | photo verdict unclear |
| inat_434820130 | batch_020_a.csv | photo verdict unclear |
| inat_434820286 | batch_020_a.csv | photo verdict unclear |
| inat_438544773 | batch_005_a.csv | islands: visible area 0.08% of the image (< 0.5%) |
| inat_455488210 | batch_004_b.csv | islands: visible area 0.14% of the image (< 0.5%) |
| inat_457371184 | batch_013_b.csv | photo verdict unclear |
| inat_462301876 | batch_032_b.csv | photo verdict unclear |
| inat_462301891 | batch_032_b.csv | photo verdict unclear |
| inat_463289992 | batch_032_b.csv | islands: visible area 0.14% of the image (< 0.5%) |
| inat_46421117 | batch_036_a.csv | islands: visible area 0.37% of the image (< 0.5%) |
| inat_47681583 | batch_029_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_507387143 | batch_032_b.csv | islands: visible area 0.48% of the image (< 0.5%) |
| inat_507387147 | batch_032_b.csv | photo verdict unclear |
| inat_518333563 | batch_019_b.csv | islands: visible area 0.28% of the image (< 0.5%) |
| inat_518333661 | batch_019_b.csv | islands: visible area 0.05% of the image (< 0.5%) |
| inat_528020333 | batch_032_a.csv | islands: visible area 0.06% of the image (< 0.5%) |
| inat_530170559 | batch_004_b.csv | islands: visible area 0.03% of the image (< 0.5%) |
| inat_538792704 | batch_019_b.csv | photo verdict unclear |
| inat_541453179 | batch_004_b.csv | islands: visible area 0.21% of the image (< 0.5%) |
| inat_542654895 | batch_019_a.csv | islands: visible area 0.04% of the image (< 0.5%) |
| inat_542654940 | batch_019_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_544540812 | batch_019_a.csv | islands: visible area 0.33% of the image (< 0.5%) |
| inat_546891188 | batch_018_b.csv | photo verdict unclear |
| inat_546891243 | batch_018_b.csv | photo verdict unclear |
| inat_548638946 | batch_004_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_549339447 | batch_018_b.csv | photo verdict unclear |
| inat_549339500 | batch_018_b.csv | photo verdict unclear |
| inat_550596986 | batch_018_b.csv | photo verdict unclear |
| inat_553350328 | batch_004_a.csv | islands: visible area 0.23% of the image (< 0.5%) |
| inat_555549475 | batch_031_b.csv | photo verdict unclear |
| inat_555610597 | batch_031_b.csv | islands: visible area 0.18% of the image (< 0.5%) |
| inat_556838820 | batch_031_b.csv | photo verdict unclear |
| inat_556838855 | batch_031_b.csv | photo verdict unclear |
| inat_556839249 | batch_004_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_556839302 | batch_004_a.csv | islands: visible area 0.09% of the image (< 0.5%) |
| inat_556839328 | batch_004_a.csv | islands: visible area 0.03% of the image (< 0.5%) |
| inat_558617185 | batch_003_b.csv | islands: visible area 0.02% of the image (< 0.5%) |
| inat_559801934 | batch_031_b.csv | islands: visible area 0.19% of the image (< 0.5%) |
| inat_559801960 | batch_031_b.csv | photo verdict unclear |
| inat_560229987 | batch_018_a.csv | photo verdict unclear |
| inat_564734988 | batch_003_b.csv | photo verdict unclear |
| inat_564735020 | batch_003_b.csv | photo verdict unclear |
| inat_564735059 | batch_003_b.csv | photo verdict unclear |
| inat_564735088 | batch_003_b.csv | photo verdict unclear |
| inat_594762113 | batch_003_a.csv | photo verdict unclear |
| inat_594762182 | batch_003_a.csv | photo verdict unclear |
| inat_594762223 | batch_003_a.csv | islands: visible area 0.01% of the image (< 0.5%) |
| inat_596391445 | batch_031_a.csv | photo verdict unclear |
| inat_608221121 | batch_003_a.csv | photo verdict unclear |
| inat_628064531 | batch_003_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_651408931 | batch_003_a.csv | islands: visible area 0.16% of the image (< 0.5%) |
| inat_678734890 | batch_017_b.csv | photo verdict unclear |
| inat_678734991 | batch_017_b.csv | islands: visible area 0.09% of the image (< 0.5%) |
| inat_688303052 | batch_031_a.csv | photo verdict unclear |
| inat_692238078 | batch_017_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_692935546 | batch_031_a.csv | islands: visible area 0.07% of the image (< 0.5%) |
| inat_693211396 | batch_031_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_697656753 | batch_031_a.csv | islands: visible area 0.04% of the image (< 0.5%) |
| inat_697656766 | batch_031_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_699644746 | batch_017_a.csv | islands: visible area 0.18% of the image (< 0.5%) |
| inat_709920046 | batch_017_a.csv | photo verdict unclear |
| inat_717799141 | batch_030_b.csv | photo verdict unclear |
| inat_718927652 | batch_002_b.csv | islands: visible area 0.23% of the image (< 0.5%) |
| inat_718927665 | batch_002_b.csv | islands: visible area 0.03% of the image (< 0.5%) |
| inat_718994002 | batch_002_a.csv | islands: visible area 0.46% of the image (< 0.5%) |
| inat_723755097 | batch_002_a.csv | photo verdict unclear |
| inat_723755108 | batch_002_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_727388756 | batch_075_b.csv | photo verdict unclear |
| inat_727488963 | batch_075_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_727490552 | batch_075_b.csv | photo verdict unclear |
| inat_727509439 | batch_075_b.csv | photo verdict unclear |
| inat_727509510 | batch_075_b.csv | photo verdict unclear |
| inat_727891382 | batch_075_a.csv | islands: visible area 0.05% of the image (< 0.5%) |
| inat_727993094 | batch_074_b.csv | photo verdict unclear |
| inat_728536640 | batch_074_a.csv | photo verdict unclear |
| inat_728554460 | batch_074_a.csv | photo verdict unclear |
| inat_728837287 | batch_073_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_729419754 | batch_073_b.csv | photo verdict unclear |
| inat_729644467 | batch_073_a.csv | photo verdict unclear |
| inat_729970983 | batch_072_b.csv | photo verdict unclear |
| inat_730016412 | batch_072_a.csv | photo verdict unclear |
| inat_730016459 | batch_072_b.csv | islands: visible area 0.22% of the image (< 0.5%) |
| inat_730051557 | batch_072_a.csv | islands: visible area 0.09% of the image (< 0.5%) |
| inat_730051566 | batch_072_a.csv | islands: visible area 0.28% of the image (< 0.5%) |
| inat_730074017 | batch_072_a.csv | photo verdict unclear |
| inat_730165313 | batch_072_a.csv | photo verdict unclear |
| inat_730312757 | batch_072_a.csv | photo verdict unclear |
| inat_730312758 | batch_072_a.csv | photo verdict unclear |
| inat_730401767 | batch_071_b.csv | photo verdict unclear |
| inat_730416156 | batch_071_b.csv | islands: visible area 0.06% of the image (< 0.5%) |
| inat_730477993 | batch_071_b.csv | photo verdict unclear |
| inat_730813448 | batch_071_b.csv | photo verdict unclear |
| inat_730829419 | batch_071_a.csv | photo verdict unclear |
| inat_730983202 | batch_071_a.csv | photo verdict unclear |
| inat_730991128 | batch_071_a.csv | photo verdict unclear |
| inat_731551046 | batch_070_b.csv | photo verdict unclear |
| inat_731564102 | batch_070_a.csv | photo verdict unclear |
| inat_731597140 | batch_070_a.csv | photo verdict unclear |
| inat_731597271 | batch_070_a.csv | photo verdict unclear |
| inat_731666988 | batch_069_b.csv | photo verdict unclear |
| inat_731667018 | batch_070_a.csv | photo verdict unclear |
| inat_731667820 | batch_070_a.csv | photo verdict unclear |
| inat_731898943 | batch_069_b.csv | photo verdict unclear |
| inat_731898985 | batch_069_b.csv | photo verdict unclear |
| inat_731937782 | batch_069_b.csv | photo verdict unclear |
| inat_731995507 | batch_069_b.csv | photo verdict unclear |
| inat_732198089 | batch_069_b.csv | islands: visible area 0.16% of the image (< 0.5%) |
| inat_732201030 | batch_069_a.csv | photo verdict unclear |
| inat_732343872 | batch_069_a.csv | photo verdict unclear |
| inat_732383796 | batch_069_a.csv | photo verdict unclear |
| inat_732637413 | batch_068_b.csv | photo verdict unclear |
| inat_732641774 | batch_068_b.csv | islands: visible area 0.11% of the image (< 0.5%) |
| inat_732644380 | batch_068_b.csv | photo verdict unclear |
| inat_732649188 | batch_068_a.csv | photo verdict unclear |
| inat_732649266 | batch_068_b.csv | photo verdict unclear |
| inat_732971900 | batch_068_a.csv | photo verdict unclear |
| inat_733048326 | batch_068_a.csv | photo verdict unclear |
| inat_733331276 | batch_067_b.csv | photo verdict unclear |
| inat_733331380 | batch_067_b.csv | photo verdict unclear |
| inat_733714810 | batch_067_a.csv | photo verdict unclear |
| inat_733714868 | batch_067_a.csv | photo verdict unclear |
| inat_73395251 | batch_035_b.csv | photo verdict unclear |
| inat_733966382 | batch_066_b.csv | photo verdict unclear |
| inat_734096268 | batch_066_b.csv | photo verdict unclear |
| inat_734096273 | batch_066_b.csv | photo verdict unclear |
| inat_734747113 | batch_016_a.csv | photo verdict unclear |
| inat_734747114 | batch_016_a.csv | photo verdict unclear |
| inat_734774355 | batch_065_b.csv | islands: visible area 0.02% of the image (< 0.5%) |
| inat_73508465 | batch_029_b.csv | islands: visible area 0.01% of the image (< 0.5%) |
| inat_735454172 | batch_065_b.csv | photo verdict unclear |
| inat_735532908 | batch_065_a.csv | photo verdict unclear |
| inat_736147478 | batch_064_b.csv | photo verdict unclear |
| inat_736147540 | batch_064_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_736392832 | batch_064_a.csv | photo verdict unclear |
| inat_736392879 | batch_064_b.csv | photo verdict unclear |
| inat_736557733 | batch_064_a.csv | photo verdict unclear |
| inat_736583782 | batch_064_a.csv | photo verdict unclear |
| inat_736725210 | batch_064_a.csv | photo verdict unclear |
| inat_736725261 | batch_063_b.csv | islands: visible area 0.05% of the image (< 0.5%) |
| inat_736725336 | batch_063_b.csv | photo verdict unclear |
| inat_736888789 | batch_030_b.csv | photo verdict unclear |
| inat_737011436 | batch_063_b.csv | photo verdict unclear |
| inat_737011611 | batch_063_a.csv | photo verdict unclear |
| inat_737019119 | batch_063_a.csv | islands: visible area 0.10% of the image (< 0.5%) |
| inat_737507309 | batch_063_a.csv | islands: visible area 0.05% of the image (< 0.5%) |
| inat_737673898 | batch_062_b.csv | photo verdict unclear |
| inat_738355563 | batch_062_b.csv | photo verdict unclear |
| inat_738401759 | batch_062_a.csv | photo verdict unclear |
| inat_738807895 | batch_062_a.csv | photo verdict unclear |
| inat_738976777 | batch_062_a.csv | islands: visible area 0.16% of the image (< 0.5%) |
| inat_738986182 | batch_062_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_739222034 | batch_062_a.csv | photo verdict unclear |
| inat_739299817 | batch_062_a.csv | photo verdict unclear |
| inat_739299825 | batch_062_a.csv | photo verdict unclear |
| inat_73969450 | batch_029_b.csv | photo verdict unclear |
| inat_739984682 | batch_016_a.csv | photo verdict unclear |
| inat_740030088 | batch_061_b.csv | photo verdict unclear |
| inat_740383645 | batch_060_b.csv | photo verdict unclear |
| inat_740559190 | batch_060_a.csv | islands: visible area 0.40% of the image (< 0.5%) |
| inat_740559220 | batch_060_a.csv | islands: visible area 0.12% of the image (< 0.5%) |
| inat_740560493 | batch_060_a.csv | islands: visible area 0.33% of the image (< 0.5%) |
| inat_740560603 | batch_060_a.csv | islands: visible area 0.21% of the image (< 0.5%) |
| inat_740686326 | batch_060_a.csv | photo verdict unclear |
| inat_741249295 | batch_059_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_741487510 | batch_059_a.csv | photo verdict unclear |
| inat_741528686 | batch_059_a.csv | photo verdict unclear |
| inat_742072058 | batch_058_b.csv | photo verdict unclear |
| inat_742135475 | batch_016_a.csv | photo verdict unclear |
| inat_742135503 | batch_016_a.csv | photo verdict unclear |
| inat_742135559 | batch_016_a.csv | photo verdict unclear |
| inat_742135700 | batch_016_a.csv | photo verdict unclear |
| inat_742135714 | batch_016_a.csv | photo verdict unclear |
| inat_742209313 | batch_058_a.csv | photo verdict unclear |
| inat_743231763 | batch_057_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_743231803 | batch_057_b.csv | islands: visible area 0.19% of the image (< 0.5%) |
| inat_743670659 | batch_057_a.csv | photo verdict unclear |
| inat_743756209 | batch_056_b.csv | islands: visible area 0.16% of the image (< 0.5%) |
| inat_743757805 | batch_056_b.csv | photo verdict unclear |
| inat_743939015 | batch_056_b.csv | islands: visible area 0.02% of the image (< 0.5%) |
| inat_743939042 | batch_056_b.csv | 177/247 boxes unreviewed (> 60%) |
| inat_743943687 | batch_056_b.csv | photo verdict unclear |
| inat_744087922 | batch_056_a.csv | photo verdict unclear |
| inat_744557669 | batch_055_b.csv | islands: visible area 0.12% of the image (< 0.5%) |
| inat_744801313 | batch_055_b.csv | photo verdict unclear |
| inat_745311321 | batch_055_a.csv | photo verdict unclear |
| inat_745311383 | batch_055_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_745450303 | batch_055_a.csv | photo verdict unclear |
| inat_746279163 | batch_054_b.csv | photo verdict unclear |
| inat_747025965 | batch_015_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_747025972 | batch_015_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_747026297 | batch_054_a.csv | photo verdict unclear |
| inat_747221967 | batch_053_b.csv | photo verdict unclear |
| inat_748083702 | batch_053_b.csv | photo verdict unclear |
| inat_748268228 | batch_053_b.csv | photo verdict unclear |
| inat_748453757 | batch_053_a.csv | photo verdict unclear |
| inat_748560041 | batch_053_a.csv | photo verdict unclear |
| inat_748560044 | batch_053_a.csv | islands: visible area 0.07% of the image (< 0.5%) |
| inat_749210329 | batch_052_b.csv | photo verdict unclear |
| inat_749538359 | batch_052_a.csv | photo verdict unclear |
| inat_749655098 | batch_052_a.csv | islands: visible area 0.08% of the image (< 0.5%) |
| inat_750111711 | batch_051_b.csv | photo verdict unclear |
| inat_750407458 | batch_051_a.csv | photo verdict unclear |
| inat_750797036 | batch_051_a.csv | photo verdict unclear |
| inat_750997453 | batch_050_b.csv | photo verdict unclear |
| inat_751571609 | batch_050_b.csv | photo verdict unclear |
| inat_751727780 | batch_050_b.csv | photo verdict unclear |
| inat_751768558 | batch_014_b.csv | photo verdict unclear |
| inat_751814099 | batch_050_a.csv | photo verdict unclear |
| inat_752216555 | batch_050_a.csv | photo verdict unclear |
| inat_752827193 | batch_049_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_752827215 | batch_049_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_753236608 | batch_049_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_753405358 | batch_049_a.csv | photo verdict unclear |
| inat_753414439 | batch_049_a.csv | islands: visible area 0.12% of the image (< 0.5%) |
| inat_755053556 | batch_048_b.csv | photo verdict unclear |
| inat_755112555 | batch_048_b.csv | photo verdict unclear |
| inat_755336479 | batch_048_a.csv | photo verdict unclear |
| inat_755350698 | batch_048_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_755460672 | batch_047_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_755523359 | batch_047_b.csv | photo verdict unclear |
| inat_755523392 | batch_047_b.csv | photo verdict unclear |
| inat_755875124 | batch_001_b.csv | islands: visible area 0.17% of the image (< 0.5%) |
| inat_756656099 | batch_047_a.csv | photo verdict unclear |
| inat_756656120 | batch_047_a.csv | photo verdict unclear |
| inat_756736447 | batch_047_a.csv | photo verdict unclear |
| inat_756754077 | batch_047_a.csv | photo verdict unclear |
| inat_757025618 | batch_046_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_757086301 | batch_046_b.csv | photo verdict unclear |
| inat_757462820 | batch_046_b.csv | photo verdict unclear |
| inat_757463222 | batch_046_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_759265969 | batch_046_a.csv | photo verdict unclear |
| inat_760240571 | batch_045_b.csv | photo verdict unclear |
| inat_760240573 | batch_045_b.csv | photo verdict unclear |
| inat_760418750 | batch_045_b.csv | photo verdict unclear |
| inat_760418751 | batch_045_b.csv | photo verdict unclear |
| inat_761206376 | batch_045_a.csv | photo verdict unclear |
| inat_761206415 | batch_045_a.csv | photo verdict unclear |
| inat_761649992 | batch_044_b.csv | photo verdict unclear |
| inat_761650017 | batch_044_b.csv | photo verdict unclear |
| inat_761823390 | batch_001_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_761949374 | batch_044_a.csv | islands: visible area 0.13% of the image (< 0.5%) |
| inat_762173505 | batch_044_a.csv | islands: visible area 0.13% of the image (< 0.5%) |
| inat_762348521 | batch_044_a.csv | photo verdict unclear |
| inat_763445755 | batch_043_a.csv | photo verdict unclear |
| inat_763543198 | batch_001_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_763834759 | batch_043_a.csv | photo verdict unclear |
| inat_764554867 | batch_043_a.csv | photo verdict unclear |
| inat_765266336 | batch_042_b.csv | photo verdict unclear |
| inat_76549048 | batch_035_b.csv | islands: visible area 0.11% of the image (< 0.5%) |
| inat_76549096 | batch_035_b.csv | islands: visible area 0.38% of the image (< 0.5%) |
| inat_765943936 | batch_042_a.csv | photo verdict unclear |
| inat_765944025 | batch_042_a.csv | photo verdict unclear |
| inat_766280451 | batch_041_b.csv | photo verdict unclear |
| inat_766296715 | batch_041_b.csv | photo verdict unclear |
| inat_767168064 | batch_030_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_767440487 | batch_041_b.csv | photo verdict unclear |
| inat_768309819 | batch_041_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_768472147 | batch_041_a.csv | islands: visible area 0.21% of the image (< 0.5%) |
| inat_769302704 | batch_040_a.csv | photo verdict unclear |
| inat_769761435 | batch_040_a.csv | islands: visible area 0.20% of the image (< 0.5%) |
| inat_769948860 | batch_039_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_769948862 | batch_039_b.csv | islands: visible area 0.02% of the image (< 0.5%) |
| inat_770452414 | batch_039_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_770506117 | batch_039_b.csv | islands: visible area 0.01% of the image (< 0.5%) |
| inat_770831204 | batch_039_b.csv | photo verdict unclear |
| inat_771405016 | batch_039_a.csv | islands: visible area 0.43% of the image (< 0.5%) |
| inat_77159902 | batch_035_b.csv | islands: visible area 0.24% of the image (< 0.5%) |
| inat_77160222 | batch_035_b.csv | islands: visible area 0.01% of the image (< 0.5%) |
| inat_771820679 | batch_039_a.csv | unusable image (note: coverage=none; herbarium sheet with pressed specimen and handwriting; handwritin) |
| inat_772974380 | batch_038_a.csv | photo verdict unclear |
| inat_775850339 | batch_036_b.csv | photo verdict unclear |
| inat_775955854 | batch_036_b.csv | photo verdict unclear |
| inat_776264665 | batch_036_b.csv | photo verdict unclear |
| inat_776265507 | batch_036_b.csv | islands: visible area 0.00% of the image (< 0.5%) |
| inat_776269581 | batch_036_b.csv | photo verdict unclear |
| inat_776512355 | batch_036_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_776773808 | batch_036_a.csv | photo verdict unclear |
| inat_776773847 | batch_036_a.csv | photo verdict unclear |
| inat_79769923 | batch_035_b.csv | islands: visible area 0.16% of the image (< 0.5%) |
| inat_84361497 | batch_013_a.csv | islands: visible area 0.06% of the image (< 0.5%) |
| inat_84381497 | batch_035_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_86556191 | batch_013_a.csv | islands: visible area 0.29% of the image (< 0.5%) |
| inat_90139768 | batch_013_a.csv | islands: visible area 0.11% of the image (< 0.5%) |
| inat_92832536 | batch_029_a.csv | islands: visible area 0.08% of the image (< 0.5%) |
| inat_98740794 | batch_035_b.csv | photo verdict unclear |
| inat_99095889 | batch_035_a.csv | islands: visible area 0.02% of the image (< 0.5%) |

## Verdict files missing (0 of 150)

none

Photos without any verdict: 1

inat_52484804

## Parse problems (1)

- WARNING inat_761949408 appears in batch_044_b.csv and batch_044_a.csv: the later file (batch_044_a.csv) is kept

## Per verdict file

| file | train pos | train neg | held pos | held neg | skipped |
|---|---|---|---|---|---|
| batch_001_a.csv | 4 | 2 | 1 | 0 | 3 |
| batch_001_b.csv | 6 | 1 | 0 | 0 | 3 |
| batch_002_a.csv | 5 | 2 | 0 | 0 | 3 |
| batch_002_b.csv | 6 | 2 | 0 | 0 | 2 |
| batch_003_a.csv | 3 | 1 | 0 | 0 | 6 |
| batch_003_b.csv | 4 | 0 | 1 | 0 | 5 |
| batch_004_a.csv | 5 | 0 | 0 | 0 | 5 |
| batch_004_b.csv | 5 | 1 | 1 | 0 | 3 |
| batch_005_a.csv | 4 | 0 | 1 | 0 | 5 |
| batch_005_b.csv | 6 | 0 | 2 | 0 | 2 |
| batch_006_a.csv | 5 | 0 | 0 | 0 | 5 |
| batch_006_b.csv | 3 | 3 | 1 | 0 | 3 |
| batch_007_a.csv | 4 | 0 | 1 | 0 | 5 |
| batch_007_b.csv | 4 | 0 | 1 | 1 | 4 |
| batch_008_a.csv | 2 | 0 | 2 | 0 | 6 |
| batch_008_b.csv | 4 | 2 | 1 | 0 | 3 |
| batch_009_a.csv | 5 | 0 | 0 | 0 | 5 |
| batch_009_b.csv | 4 | 3 | 0 | 0 | 3 |
| batch_010_a.csv | 2 | 0 | 0 | 0 | 8 |
| batch_010_b.csv | 4 | 1 | 0 | 0 | 5 |
| batch_011_a.csv | 4 | 0 | 0 | 0 | 6 |
| batch_011_b.csv | 5 | 2 | 0 | 0 | 3 |
| batch_012_a.csv | 2 | 1 | 2 | 0 | 5 |
| batch_012_b.csv | 7 | 3 | 0 | 0 | 0 |
| batch_013_a.csv | 6 | 0 | 0 | 0 | 3 |
| batch_013_b.csv | 4 | 0 | 1 | 0 | 5 |
| batch_014_a.csv | 3 | 1 | 0 | 3 | 3 |
| batch_014_b.csv | 2 | 4 | 0 | 3 | 1 |
| batch_015_a.csv | 0 | 6 | 0 | 2 | 2 |
| batch_015_b.csv | 0 | 7 | 0 | 3 | 0 |
| batch_016_a.csv | 0 | 1 | 0 | 1 | 8 |
| batch_016_b.csv | 4 | 3 | 0 | 3 | 0 |
| batch_017_a.csv | 5 | 2 | 0 | 0 | 3 |
| batch_017_b.csv | 5 | 3 | 0 | 0 | 2 |
| batch_018_a.csv | 1 | 3 | 0 | 5 | 1 |
| batch_018_b.csv | 4 | 0 | 1 | 0 | 5 |
| batch_019_a.csv | 4 | 0 | 1 | 2 | 3 |
| batch_019_b.csv | 4 | 1 | 2 | 0 | 3 |
| batch_020_a.csv | 0 | 6 | 0 | 0 | 4 |
| batch_020_b.csv | 5 | 0 | 0 | 0 | 5 |
| batch_021_a.csv | 2 | 5 | 1 | 0 | 2 |
| batch_021_b.csv | 0 | 9 | 0 | 0 | 1 |
| batch_022_a.csv | 0 | 7 | 0 | 0 | 3 |
| batch_022_b.csv | 1 | 4 | 1 | 0 | 4 |
| batch_023_a.csv | 2 | 2 | 0 | 1 | 5 |
| batch_023_b.csv | 2 | 4 | 0 | 0 | 4 |
| batch_024_a.csv | 1 | 2 | 2 | 0 | 5 |
| batch_024_b.csv | 0 | 5 | 0 | 0 | 5 |
| batch_025_a.csv | 3 | 0 | 0 | 0 | 7 |
| batch_025_b.csv | 0 | 6 | 0 | 0 | 4 |
| batch_026_a.csv | 2 | 4 | 0 | 0 | 4 |
| batch_026_b.csv | 0 | 9 | 0 | 0 | 1 |
| batch_027_a.csv | 4 | 3 | 0 | 0 | 3 |
| batch_027_b.csv | 0 | 8 | 0 | 0 | 2 |
| batch_028_a.csv | 1 | 5 | 1 | 1 | 2 |
| batch_028_b.csv | 1 | 7 | 0 | 0 | 2 |
| batch_029_a.csv | 1 | 7 | 0 | 1 | 1 |
| batch_029_b.csv | 1 | 3 | 0 | 0 | 6 |
| batch_030_a.csv | 0 | 5 | 0 | 2 | 3 |
| batch_030_b.csv | 1 | 6 | 0 | 1 | 2 |
| batch_031_a.csv | 1 | 1 | 2 | 0 | 6 |
| batch_031_b.csv | 0 | 4 | 0 | 0 | 6 |
| batch_032_a.csv | 1 | 8 | 0 | 0 | 1 |
| batch_032_b.csv | 1 | 3 | 0 | 1 | 5 |
| batch_033_a.csv | 2 | 2 | 0 | 2 | 4 |
| batch_033_b.csv | 1 | 5 | 0 | 0 | 4 |
| batch_034_a.csv | 0 | 4 | 0 | 3 | 3 |
| batch_034_b.csv | 3 | 2 | 0 | 0 | 5 |
| batch_035_a.csv | 2 | 4 | 0 | 2 | 2 |
| batch_035_b.csv | 0 | 2 | 0 | 0 | 8 |
| batch_036_a.csv | 0 | 5 | 0 | 1 | 4 |
| batch_036_b.csv | 0 | 4 | 0 | 0 | 6 |
| batch_037_a.csv | 0 | 9 | 0 | 1 | 0 |
| batch_037_b.csv | 1 | 7 | 0 | 2 | 0 |
| batch_038_a.csv | 0 | 8 | 0 | 1 | 1 |
| batch_038_b.csv | 0 | 8 | 0 | 2 | 0 |
| batch_039_a.csv | 0 | 8 | 0 | 0 | 2 |
| batch_039_b.csv | 0 | 5 | 0 | 0 | 5 |
| batch_040_a.csv | 0 | 6 | 0 | 2 | 2 |
| batch_040_b.csv | 0 | 10 | 0 | 0 | 0 |
| batch_041_a.csv | 0 | 8 | 0 | 0 | 2 |
| batch_041_b.csv | 0 | 7 | 0 | 0 | 3 |
| batch_042_a.csv | 0 | 5 | 0 | 3 | 2 |
| batch_042_b.csv | 0 | 7 | 0 | 2 | 1 |
| batch_043_a.csv | 0 | 6 | 0 | 1 | 3 |
| batch_043_b.csv | 0 | 8 | 0 | 2 | 0 |
| batch_044_a.csv | 0 | 6 | 0 | 2 | 3 |
| batch_044_b.csv | 0 | 7 | 0 | 0 | 2 |
| batch_045_a.csv | 0 | 8 | 0 | 0 | 2 |
| batch_045_b.csv | 1 | 5 | 0 | 0 | 4 |
| batch_046_a.csv | 0 | 6 | 0 | 3 | 1 |
| batch_046_b.csv | 0 | 6 | 0 | 0 | 4 |
| batch_047_a.csv | 0 | 6 | 0 | 0 | 4 |
| batch_047_b.csv | 0 | 6 | 0 | 1 | 3 |
| batch_048_a.csv | 3 | 5 | 0 | 0 | 2 |
| batch_048_b.csv | 0 | 8 | 0 | 0 | 2 |
| batch_049_a.csv | 0 | 8 | 0 | 0 | 2 |
| batch_049_b.csv | 0 | 6 | 0 | 1 | 3 |
| batch_050_a.csv | 0 | 6 | 0 | 2 | 2 |
| batch_050_b.csv | 1 | 4 | 0 | 2 | 3 |
| batch_051_a.csv | 0 | 8 | 0 | 0 | 2 |
| batch_051_b.csv | 2 | 6 | 0 | 1 | 1 |
| batch_052_a.csv | 0 | 6 | 0 | 2 | 2 |
| batch_052_b.csv | 0 | 7 | 0 | 2 | 1 |
| batch_053_a.csv | 1 | 5 | 0 | 1 | 3 |
| batch_053_b.csv | 0 | 5 | 0 | 2 | 3 |
| batch_054_a.csv | 0 | 7 | 0 | 2 | 1 |
| batch_054_b.csv | 0 | 8 | 0 | 1 | 1 |
| batch_055_a.csv | 0 | 7 | 0 | 0 | 3 |
| batch_055_b.csv | 0 | 6 | 0 | 2 | 2 |
| batch_056_a.csv | 0 | 9 | 0 | 0 | 1 |
| batch_056_b.csv | 0 | 2 | 0 | 3 | 5 |
| batch_057_a.csv | 0 | 7 | 0 | 1 | 2 |
| batch_057_b.csv | 0 | 8 | 0 | 1 | 1 |
| batch_058_a.csv | 0 | 8 | 0 | 1 | 1 |
| batch_058_b.csv | 2 | 6 | 0 | 1 | 1 |
| batch_059_a.csv | 0 | 6 | 0 | 2 | 2 |
| batch_059_b.csv | 1 | 6 | 0 | 2 | 1 |
| batch_060_a.csv | 0 | 5 | 0 | 0 | 5 |
| batch_060_b.csv | 0 | 9 | 0 | 0 | 1 |
| batch_061_a.csv | 0 | 8 | 0 | 2 | 0 |
| batch_061_b.csv | 0 | 7 | 0 | 2 | 1 |
| batch_062_a.csv | 1 | 0 | 0 | 2 | 7 |
| batch_062_b.csv | 0 | 7 | 0 | 1 | 2 |
| batch_063_a.csv | 1 | 6 | 0 | 0 | 3 |
| batch_063_b.csv | 0 | 6 | 0 | 1 | 3 |
| batch_064_a.csv | 0 | 5 | 0 | 1 | 4 |
| batch_064_b.csv | 0 | 2 | 0 | 5 | 3 |
| batch_065_a.csv | 0 | 9 | 0 | 0 | 1 |
| batch_065_b.csv | 1 | 5 | 0 | 2 | 2 |
| batch_066_a.csv | 0 | 9 | 0 | 1 | 0 |
| batch_066_b.csv | 0 | 6 | 0 | 1 | 3 |
| batch_067_a.csv | 0 | 6 | 0 | 2 | 2 |
| batch_067_b.csv | 0 | 6 | 0 | 2 | 2 |
| batch_068_a.csv | 0 | 6 | 0 | 1 | 3 |
| batch_068_b.csv | 1 | 5 | 0 | 0 | 4 |
| batch_069_a.csv | 0 | 5 | 0 | 2 | 3 |
| batch_069_b.csv | 0 | 4 | 0 | 0 | 6 |
| batch_070_a.csv | 0 | 5 | 0 | 0 | 5 |
| batch_070_b.csv | 1 | 8 | 0 | 0 | 1 |
| batch_071_a.csv | 0 | 7 | 0 | 0 | 3 |
| batch_071_b.csv | 1 | 5 | 0 | 0 | 4 |
| batch_072_a.csv | 0 | 3 | 0 | 0 | 7 |
| batch_072_b.csv | 0 | 6 | 0 | 2 | 2 |
| batch_073_a.csv | 0 | 9 | 0 | 0 | 1 |
| batch_073_b.csv | 2 | 3 | 0 | 3 | 2 |
| batch_074_a.csv | 0 | 7 | 0 | 1 | 2 |
| batch_074_b.csv | 1 | 6 | 0 | 2 | 1 |
| batch_075_a.csv | 0 | 5 | 0 | 4 | 1 |
| batch_075_b.csv | 0 | 5 | 0 | 0 | 5 |

Previews of this run (kept boxes in magenta, grey = neutralised): inat_102889006, inat_175127124, inat_226087767, inat_233299399, inat_303328449, inat_359297101, inat_403317417, inat_403317460, inat_403317511, inat_46837748, inat_528020283, inat_538811388, inat_661195369, inat_741957244, inat_748453710, inat_94570766
