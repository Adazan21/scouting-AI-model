# Web cannabis: verdicts -> training data

Verdict files read: 66 of 150 expected; photos with a usable verdict: 660 of 1500.

Options: --cluster keep.

## Photos per decision

| decision | photos |
|---|---|
| train positive | 34 |
| train negative | 280 |
| held out positive | 5 |
| held out negative | 48 |
| skipped | 293 |

Photo verdicts given by the reviewers: female_or_no_sacs 320, male_sacs_visible 237, not_cannabis_or_unusable 10, unclear 93

Files written: held-out linked 53, train greyed 34, train linked 280

By source tier:

| tier | train pos | train neg | held pos | held neg | skipped |
|---|---|---|---|---|---|
| budding | 5 | 43 | 2 | 11 | 54 |
| commons | 2 | 1 | 0 | 0 | 6 |
| flowering | 3 | 49 | 0 | 2 | 31 |
| male | 20 | 17 | 3 | 1 | 150 |
| other | 4 | 170 | 0 | 34 | 52 |

## Boxes kept

- training positives: 896 boxes on 34 photos
- of these, 110 carry the reviewer note `cluster` (one box over 2-3 sacs)
- duplicates merged (IoU > 0.6): 0
- real_sac boxes that enclosed other kept boxes and were greyed instead of kept (clump boxes): 85
- real_sac boxes dropped because they lie inside one larger kept box: 19
- held-out positives: 116 boxes on 5 photos
- coverage tag of training positives: most 29, complete 5 (`missing` is treated as `most`)

## Box size (longer side, px, at the training-copy scale)

| px | boxes |
|---|---|
| 0-8 | 0 |
| 8-16 | 1 |
| 16-32 | 81 |
| 32-64 | 413 |
| 64-128 | 319 |
| 128-256 | 78 |
| 256-... | 4 |

median 60 px, 5th-95th percentile 28-155 px

## Greyed area (training positives)

- photos with any grey: 34 of 34
- grey regions by origin: unreviewed box 402, unclear box 391, cluster box 85, missed region 52
- share of the image greyed, among those: median 4.4%, mean 7.4%, 90th percentile 18.4%, max 33.2%
- photos by greyed share: 0%-5%: 19, 5%-15%: 10, 15%-30%: 4, 30%-45%: 1

## Skipped photos (293)

| reason | photos |
|---|---|
| coverage=partial | 166 |
| photo verdict unclear | 93 |
| male sacs visible but no real_sac box (no labels) | 29 |
| inconsistent: verdict not_cannabis_or_unusable but  box(es) | 2 |
| unreviewed (> 60%) | 2 |
| coverage=none | 1 |

| photo | verdict file | reason |
|---|---|---|
| commons_151276109 | batch_001_a.csv | male sacs visible but no real_sac box (no labels) |
| commons_151276110 | batch_001_a.csv | coverage=partial |
| commons_25569761 | batch_001_a.csv | coverage=partial |
| commons_26057368 | batch_001_a.csv | coverage=partial |
| commons_7901026 | batch_001_a.csv | coverage=partial |
| commons_9421727 | batch_001_a.csv | coverage=partial |
| inat_110369163 | batch_029_a.csv | coverage=partial |
| inat_113503792 | batch_028_b.csv | coverage=partial |
| inat_113504345 | batch_028_b.csv | coverage=partial |
| inat_113504401 | batch_028_b.csv | coverage=partial |
| inat_122411436 | batch_035_a.csv | coverage=partial |
| inat_143780456 | batch_028_a.csv | coverage=partial |
| inat_151543345 | batch_028_a.csv | coverage=partial |
| inat_151543402 | batch_028_a.csv | photo verdict unclear |
| inat_151798586 | batch_028_a.csv | photo verdict unclear |
| inat_157174285 | batch_027_b.csv | photo verdict unclear |
| inat_167531862 | batch_027_b.csv | photo verdict unclear |
| inat_167717565 | batch_027_a.csv | coverage=partial |
| inat_168062312 | batch_027_a.csv | photo verdict unclear |
| inat_168064645 | batch_035_a.csv | photo verdict unclear |
| inat_169474323 | batch_027_a.csv | coverage=partial |
| inat_169594562 | batch_027_a.csv | coverage=partial |
| inat_169722467 | batch_027_a.csv | photo verdict unclear |
| inat_169722479 | batch_027_a.csv | coverage=partial |
| inat_171055906 | batch_026_b.csv | photo verdict unclear |
| inat_171648540 | batch_026_a.csv | coverage=partial |
| inat_172143617 | batch_026_a.csv | photo verdict unclear |
| inat_174117207 | batch_026_a.csv | photo verdict unclear |
| inat_175127127 | batch_026_a.csv | coverage=partial |
| inat_179583549 | batch_010_b.csv | photo verdict unclear |
| inat_183271328 | batch_010_b.csv | coverage=partial |
| inat_184309408 | batch_010_b.csv | coverage=partial |
| inat_184309415 | batch_010_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_184309420 | batch_010_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_185983162 | batch_010_a.csv | coverage=partial |
| inat_185983199 | batch_010_a.csv | coverage=partial |
| inat_185983229 | batch_010_a.csv | coverage=partial |
| inat_190562451 | batch_010_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_190562471 | batch_010_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_190562496 | batch_010_a.csv | coverage=partial |
| inat_195347367 | batch_009_b.csv | photo verdict unclear |
| inat_195347372 | batch_010_a.csv | photo verdict unclear |
| inat_195347377 | batch_010_a.csv | photo verdict unclear |
| inat_195347380 | batch_010_a.csv | photo verdict unclear |
| inat_205104734 | batch_009_b.csv | coverage=partial |
| inat_211082126 | batch_009_b.csv | coverage=partial |
| inat_213826045 | batch_009_b.csv | photo verdict unclear |
| inat_214294514 | batch_034_b.csv | photo verdict unclear |
| inat_218774433 | batch_009_b.csv | photo verdict unclear |
| inat_223232482 | batch_009_a.csv | coverage=partial |
| inat_223232500 | batch_009_a.csv | coverage=partial |
| inat_223232523 | batch_009_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_223232549 | batch_009_a.csv | coverage=partial |
| inat_223403339 | batch_009_a.csv | coverage=partial |
| inat_223403352 | batch_009_a.csv | coverage=partial |
| inat_223403366 | batch_009_a.csv | coverage=partial |
| inat_223403674 | batch_009_a.csv | coverage=partial |
| inat_223403694 | batch_009_a.csv | coverage=partial |
| inat_223403713 | batch_009_a.csv | photo verdict unclear |
| inat_224865618 | batch_008_b.csv | coverage=partial |
| inat_224865674 | batch_008_b.csv | coverage=partial |
| inat_224865729 | batch_008_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_229850593 | batch_008_b.csv | coverage=partial |
| inat_229850608 | batch_008_b.csv | coverage=partial |
| inat_233437040 | batch_008_b.csv | coverage=partial |
| inat_233437058 | batch_008_b.csv | coverage=partial |
| inat_234658407 | batch_034_b.csv | coverage=partial |
| inat_245156285 | batch_034_b.csv | inconsistent: verdict not_cannabis_or_unusable but 4 real_sac box(es) |
| inat_245156302 | batch_034_b.csv | inconsistent: verdict not_cannabis_or_unusable but 8 real_sac box(es) |
| inat_267298252 | batch_008_a.csv | coverage=partial |
| inat_267298282 | batch_008_b.csv | coverage=partial |
| inat_273493647 | batch_008_a.csv | coverage=partial |
| inat_285506213 | batch_008_a.csv | coverage=partial |
| inat_289655884 | batch_008_a.csv | coverage=partial |
| inat_289655943 | batch_008_a.csv | coverage=partial |
| inat_292813907 | batch_034_b.csv | photo verdict unclear |
| inat_294274200 | batch_008_a.csv | coverage=partial |
| inat_294274220 | batch_008_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_295296141 | batch_007_b.csv | coverage=partial |
| inat_295296164 | batch_008_a.csv | coverage=partial |
| inat_300902950 | batch_034_b.csv | photo verdict unclear |
| inat_301668806 | batch_007_b.csv | coverage=partial |
| inat_301668830 | batch_007_b.csv | coverage=partial |
| inat_303532569 | batch_007_b.csv | coverage=partial |
| inat_306368516 | batch_007_b.csv | coverage=partial |
| inat_306368534 | batch_007_b.csv | coverage=partial |
| inat_306368541 | batch_007_b.csv | coverage=partial |
| inat_306369268 | batch_007_b.csv | coverage=partial |
| inat_309517951 | batch_007_a.csv | photo verdict unclear |
| inat_309517992 | batch_007_a.csv | coverage=partial |
| inat_309599561 | batch_007_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_311833450 | batch_007_a.csv | coverage=partial |
| inat_31373124 | batch_029_b.csv | photo verdict unclear |
| inat_31373134 | batch_030_a.csv | photo verdict unclear |
| inat_31373136 | batch_030_a.csv | photo verdict unclear |
| inat_315616854 | batch_034_a.csv | photo verdict unclear |
| inat_315812901 | batch_034_a.csv | photo verdict unclear |
| inat_316158168 | batch_007_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_316158226 | batch_007_a.csv | coverage=partial |
| inat_316158272 | batch_007_a.csv | coverage=partial |
| inat_316158318 | batch_007_a.csv | coverage=partial |
| inat_317084506 | batch_034_a.csv | photo verdict unclear |
| inat_317454869 | batch_007_a.csv | coverage=partial |
| inat_317499556 | batch_006_b.csv | coverage=partial |
| inat_317499558 | batch_006_b.csv | coverage=partial |
| inat_317499568 | batch_007_a.csv | photo verdict unclear |
| inat_317871403 | batch_033_b.csv | photo verdict unclear |
| inat_317871463 | batch_033_b.csv | photo verdict unclear |
| inat_322146873 | batch_033_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_323046798 | batch_006_b.csv | coverage=partial |
| inat_323132721 | batch_006_b.csv | coverage=partial |
| inat_328455614 | batch_033_b.csv | photo verdict unclear |
| inat_330715271 | batch_006_b.csv | coverage=partial |
| inat_34819791 | batch_029_b.csv | photo verdict unclear |
| inat_359297864 | batch_006_a.csv | coverage=partial |
| inat_359298115 | batch_006_a.csv | photo verdict unclear |
| inat_359304857 | batch_006_b.csv | coverage=partial |
| inat_361208044 | batch_006_a.csv | coverage=partial |
| inat_384080038 | batch_006_a.csv | coverage=partial |
| inat_389366224 | batch_033_a.csv | photo verdict unclear |
| inat_389466418 | batch_033_a.csv | coverage=partial |
| inat_391467662 | batch_006_a.csv | coverage=partial |
| inat_394761140 | batch_033_a.csv | coverage=partial |
| inat_394761154 | batch_033_a.csv | coverage=partial |
| inat_396028057 | batch_033_a.csv | coverage=partial |
| inat_396393483 | batch_006_a.csv | photo verdict unclear |
| inat_396393501 | batch_006_a.csv | photo verdict unclear |
| inat_396528265 | batch_006_a.csv | coverage=partial |
| inat_398223239 | batch_006_a.csv | coverage=partial |
| inat_402909132 | batch_005_b.csv | coverage=partial |
| inat_402909177 | batch_005_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_403317559 | batch_005_b.csv | coverage=partial |
| inat_406510838 | batch_005_b.csv | coverage=partial |
| inat_406836219 | batch_005_b.csv | coverage=partial |
| inat_407945446 | batch_005_b.csv | coverage=partial |
| inat_409828273 | batch_005_a.csv | coverage=partial |
| inat_409828946 | batch_005_a.csv | coverage=partial |
| inat_409828949 | batch_005_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_409828957 | batch_005_a.csv | coverage=partial |
| inat_417478092 | batch_005_a.csv | coverage=none |
| inat_417478283 | batch_005_a.csv | 128/198 boxes unreviewed (> 60%) |
| inat_418640773 | batch_005_a.csv | photo verdict unclear |
| inat_431201732 | batch_033_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_43302689 | batch_029_b.csv | coverage=partial |
| inat_43302713 | batch_029_b.csv | photo verdict unclear |
| inat_438544773 | batch_005_a.csv | coverage=partial |
| inat_438544784 | batch_004_b.csv | coverage=partial |
| inat_455488210 | batch_004_b.csv | coverage=partial |
| inat_462301876 | batch_032_b.csv | photo verdict unclear |
| inat_462301891 | batch_032_b.csv | photo verdict unclear |
| inat_463289992 | batch_032_b.csv | coverage=partial |
| inat_47681583 | batch_029_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_507387143 | batch_032_b.csv | coverage=partial |
| inat_507387147 | batch_032_b.csv | photo verdict unclear |
| inat_527534426 | batch_032_b.csv | coverage=partial |
| inat_528020333 | batch_032_a.csv | coverage=partial |
| inat_530170559 | batch_004_b.csv | coverage=partial |
| inat_530170588 | batch_004_b.csv | coverage=partial |
| inat_541453179 | batch_004_b.csv | coverage=partial |
| inat_542851648 | batch_004_b.csv | coverage=partial |
| inat_548359661 | batch_004_b.csv | coverage=partial |
| inat_548638946 | batch_004_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_548638969 | batch_004_a.csv | coverage=partial |
| inat_548638986 | batch_004_a.csv | coverage=partial |
| inat_548639011 | batch_004_b.csv | coverage=partial |
| inat_553350328 | batch_004_a.csv | coverage=partial |
| inat_553396363 | batch_004_a.csv | coverage=partial |
| inat_555549475 | batch_031_b.csv | photo verdict unclear |
| inat_555610597 | batch_031_b.csv | coverage=partial |
| inat_556308886 | batch_004_a.csv | coverage=partial |
| inat_556838820 | batch_031_b.csv | photo verdict unclear |
| inat_556838855 | batch_031_b.csv | photo verdict unclear |
| inat_556839249 | batch_004_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_556839273 | batch_004_a.csv | coverage=partial |
| inat_556839302 | batch_004_a.csv | coverage=partial |
| inat_556839328 | batch_004_a.csv | coverage=partial |
| inat_558617185 | batch_003_b.csv | coverage=partial |
| inat_558617188 | batch_003_b.csv | coverage=partial |
| inat_558617211 | batch_003_b.csv | coverage=partial |
| inat_559764901 | batch_003_b.csv | coverage=partial |
| inat_559801934 | batch_031_b.csv | coverage=partial |
| inat_559801960 | batch_031_b.csv | photo verdict unclear |
| inat_564734988 | batch_003_b.csv | photo verdict unclear |
| inat_564735020 | batch_003_b.csv | photo verdict unclear |
| inat_564735059 | batch_003_b.csv | photo verdict unclear |
| inat_564735088 | batch_003_b.csv | photo verdict unclear |
| inat_574666175 | batch_003_a.csv | coverage=partial |
| inat_574666209 | batch_003_b.csv | coverage=partial |
| inat_594762113 | batch_003_a.csv | photo verdict unclear |
| inat_594762182 | batch_003_a.csv | photo verdict unclear |
| inat_594762223 | batch_003_a.csv | coverage=partial |
| inat_596391068 | batch_031_a.csv | coverage=partial |
| inat_596391445 | batch_031_a.csv | photo verdict unclear |
| inat_608221121 | batch_003_a.csv | photo verdict unclear |
| inat_627403393 | batch_003_a.csv | coverage=partial |
| inat_628064531 | batch_003_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_651408931 | batch_003_a.csv | coverage=partial |
| inat_651408967 | batch_003_a.csv | coverage=partial |
| inat_655772497 | batch_002_b.csv | coverage=partial |
| inat_661167737 | batch_002_b.csv | coverage=partial |
| inat_688303052 | batch_031_a.csv | photo verdict unclear |
| inat_692935546 | batch_031_a.csv | coverage=partial |
| inat_693211396 | batch_031_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_697656753 | batch_031_a.csv | coverage=partial |
| inat_697656766 | batch_031_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_717799141 | batch_030_b.csv | photo verdict unclear |
| inat_718927652 | batch_002_b.csv | coverage=partial |
| inat_718927665 | batch_002_b.csv | coverage=partial |
| inat_718994002 | batch_002_a.csv | coverage=partial |
| inat_718994045 | batch_002_b.csv | coverage=partial |
| inat_721989400 | batch_002_a.csv | coverage=partial |
| inat_721989532 | batch_002_a.csv | coverage=partial |
| inat_723755097 | batch_002_a.csv | photo verdict unclear |
| inat_723755107 | batch_002_a.csv | coverage=partial |
| inat_723755108 | batch_002_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_73395251 | batch_035_b.csv | photo verdict unclear |
| inat_73508465 | batch_029_b.csv | coverage=partial |
| inat_736888789 | batch_030_b.csv | photo verdict unclear |
| inat_738401759 | batch_062_a.csv | photo verdict unclear |
| inat_738807895 | batch_062_a.csv | photo verdict unclear |
| inat_738976777 | batch_062_a.csv | coverage=partial |
| inat_738986182 | batch_062_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_739222034 | batch_062_a.csv | photo verdict unclear |
| inat_739299817 | batch_062_a.csv | photo verdict unclear |
| inat_739299825 | batch_062_a.csv | photo verdict unclear |
| inat_73969450 | batch_029_b.csv | photo verdict unclear |
| inat_740030088 | batch_061_b.csv | photo verdict unclear |
| inat_740383645 | batch_060_b.csv | photo verdict unclear |
| inat_740559190 | batch_060_a.csv | coverage=partial |
| inat_740559220 | batch_060_a.csv | coverage=partial |
| inat_740560493 | batch_060_a.csv | coverage=partial |
| inat_740560603 | batch_060_a.csv | coverage=partial |
| inat_740686326 | batch_060_a.csv | photo verdict unclear |
| inat_741249295 | batch_059_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_741487510 | batch_059_a.csv | photo verdict unclear |
| inat_741528686 | batch_059_a.csv | photo verdict unclear |
| inat_741957170 | batch_058_b.csv | coverage=partial |
| inat_742072058 | batch_058_b.csv | photo verdict unclear |
| inat_742209313 | batch_058_a.csv | photo verdict unclear |
| inat_743231763 | batch_057_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_743231803 | batch_057_b.csv | coverage=partial |
| inat_743670659 | batch_057_a.csv | photo verdict unclear |
| inat_743756209 | batch_056_b.csv | coverage=partial |
| inat_743757805 | batch_056_b.csv | photo verdict unclear |
| inat_743939015 | batch_056_b.csv | coverage=partial |
| inat_743939042 | batch_056_b.csv | 177/247 boxes unreviewed (> 60%) |
| inat_743943687 | batch_056_b.csv | photo verdict unclear |
| inat_744087922 | batch_056_a.csv | photo verdict unclear |
| inat_744557669 | batch_055_b.csv | coverage=partial |
| inat_744801313 | batch_055_b.csv | photo verdict unclear |
| inat_745311321 | batch_055_a.csv | photo verdict unclear |
| inat_745311383 | batch_055_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_745450303 | batch_055_a.csv | photo verdict unclear |
| inat_746279163 | batch_054_b.csv | photo verdict unclear |
| inat_747026297 | batch_054_a.csv | photo verdict unclear |
| inat_747221967 | batch_053_b.csv | photo verdict unclear |
| inat_747505751 | batch_002_a.csv | coverage=partial |
| inat_747826609 | batch_001_b.csv | coverage=partial |
| inat_747827062 | batch_001_b.csv | coverage=partial |
| inat_747827130 | batch_001_b.csv | coverage=partial |
| inat_747827161 | batch_002_a.csv | coverage=partial |
| inat_748083702 | batch_053_b.csv | photo verdict unclear |
| inat_748268228 | batch_053_b.csv | photo verdict unclear |
| inat_748453757 | batch_053_a.csv | photo verdict unclear |
| inat_748560041 | batch_053_a.csv | photo verdict unclear |
| inat_748560044 | batch_053_a.csv | coverage=partial |
| inat_749210329 | batch_052_b.csv | photo verdict unclear |
| inat_749538359 | batch_052_a.csv | photo verdict unclear |
| inat_749655098 | batch_052_a.csv | coverage=partial |
| inat_750003899 | batch_051_b.csv | coverage=partial |
| inat_750003999 | batch_051_b.csv | coverage=partial |
| inat_750111711 | batch_051_b.csv | photo verdict unclear |
| inat_750407458 | batch_051_a.csv | photo verdict unclear |
| inat_750797036 | batch_051_a.csv | photo verdict unclear |
| inat_755875124 | batch_001_b.csv | coverage=partial |
| inat_755875130 | batch_001_b.csv | coverage=partial |
| inat_759577923 | batch_030_b.csv | coverage=partial |
| inat_761823390 | batch_001_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_763543195 | batch_001_b.csv | coverage=partial |
| inat_763543198 | batch_001_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_76549048 | batch_035_b.csv | coverage=partial |
| inat_76549096 | batch_035_b.csv | coverage=partial |
| inat_767168064 | batch_030_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_77159902 | batch_035_b.csv | coverage=partial |
| inat_77160222 | batch_035_b.csv | coverage=partial |
| inat_772974380 | batch_038_a.csv | photo verdict unclear |
| inat_773444832 | batch_001_b.csv | coverage=partial |
| inat_773491274 | batch_037_b.csv | coverage=partial |
| inat_79769923 | batch_035_b.csv | coverage=partial |
| inat_84381497 | batch_035_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_92832536 | batch_029_a.csv | coverage=partial |
| inat_98740794 | batch_035_b.csv | photo verdict unclear |
| inat_99095889 | batch_035_a.csv | coverage=partial |

## Verdict files missing (84 of 150)

batch_011_a, batch_011_b, batch_012_a, batch_012_b, batch_013_a, batch_013_b, batch_014_a, batch_014_b, batch_015_a, batch_015_b, batch_016_a, batch_016_b, batch_017_a, batch_017_b, batch_018_a, batch_018_b, batch_019_a, batch_019_b, batch_020_a, batch_020_b, batch_021_a, batch_021_b, batch_022_a, batch_022_b, batch_023_a, batch_023_b, batch_024_a, batch_024_b, batch_025_a, batch_025_b, batch_036_a, batch_036_b, batch_038_b, batch_039_a, batch_039_b, batch_040_a, batch_040_b, batch_041_a, batch_041_b, batch_042_a, batch_042_b, batch_043_a, batch_043_b, batch_044_a, batch_044_b, batch_045_a, batch_045_b, batch_046_a, batch_046_b, batch_047_a, batch_047_b, batch_048_a, batch_048_b, batch_049_a, batch_049_b, batch_050_a, batch_050_b, batch_062_b, batch_063_a, batch_063_b, batch_064_a, batch_064_b, batch_065_a, batch_065_b, batch_066_a, batch_066_b, batch_067_a, batch_067_b, batch_068_a, batch_068_b, batch_069_a, batch_069_b, batch_070_a, batch_070_b, batch_071_a, batch_071_b, batch_072_a, batch_072_b, batch_073_a, batch_073_b, batch_074_a, batch_074_b, batch_075_a, batch_075_b

Photos without any verdict: 840

## Parse problems (0)

none

## Per verdict file

| file | train pos | train neg | held pos | held neg | skipped |
|---|---|---|---|---|---|
| batch_001_a.csv | 2 | 2 | 0 | 0 | 6 |
| batch_001_b.csv | 0 | 1 | 0 | 0 | 9 |
| batch_002_a.csv | 0 | 2 | 0 | 0 | 8 |
| batch_002_b.csv | 3 | 2 | 0 | 0 | 5 |
| batch_003_a.csv | 0 | 1 | 0 | 0 | 9 |
| batch_003_b.csv | 1 | 0 | 0 | 0 | 9 |
| batch_004_a.csv | 0 | 0 | 0 | 0 | 10 |
| batch_004_b.csv | 1 | 1 | 0 | 0 | 8 |
| batch_005_a.csv | 1 | 0 | 1 | 0 | 8 |
| batch_005_b.csv | 4 | 0 | 0 | 0 | 6 |
| batch_006_a.csv | 1 | 0 | 0 | 0 | 9 |
| batch_006_b.csv | 1 | 3 | 0 | 0 | 6 |
| batch_007_a.csv | 0 | 0 | 0 | 0 | 10 |
| batch_007_b.csv | 1 | 0 | 0 | 1 | 8 |
| batch_008_a.csv | 0 | 0 | 2 | 0 | 8 |
| batch_008_b.csv | 0 | 2 | 0 | 0 | 8 |
| batch_009_a.csv | 0 | 0 | 0 | 0 | 10 |
| batch_009_b.csv | 2 | 3 | 0 | 0 | 5 |
| batch_010_a.csv | 1 | 0 | 0 | 0 | 9 |
| batch_010_b.csv | 4 | 1 | 0 | 0 | 5 |
| batch_026_a.csv | 2 | 4 | 0 | 0 | 4 |
| batch_026_b.csv | 0 | 9 | 0 | 0 | 1 |
| batch_027_a.csv | 1 | 3 | 0 | 0 | 6 |
| batch_027_b.csv | 0 | 8 | 0 | 0 | 2 |
| batch_028_a.csv | 0 | 5 | 0 | 1 | 4 |
| batch_028_b.csv | 0 | 7 | 0 | 0 | 3 |
| batch_029_a.csv | 0 | 7 | 0 | 1 | 2 |
| batch_029_b.csv | 0 | 3 | 0 | 0 | 7 |
| batch_030_a.csv | 0 | 5 | 0 | 2 | 3 |
| batch_030_b.csv | 0 | 6 | 0 | 1 | 3 |
| batch_031_a.csv | 0 | 1 | 2 | 0 | 7 |
| batch_031_b.csv | 0 | 4 | 0 | 0 | 6 |
| batch_032_a.csv | 1 | 8 | 0 | 0 | 1 |
| batch_032_b.csv | 0 | 3 | 0 | 1 | 6 |
| batch_033_a.csv | 0 | 2 | 0 | 2 | 6 |
| batch_033_b.csv | 1 | 5 | 0 | 0 | 4 |
| batch_034_a.csv | 0 | 4 | 0 | 3 | 3 |
| batch_034_b.csv | 2 | 2 | 0 | 0 | 6 |
| batch_035_a.csv | 1 | 4 | 0 | 2 | 3 |
| batch_035_b.csv | 0 | 2 | 0 | 0 | 8 |
| batch_037_a.csv | 0 | 9 | 0 | 1 | 0 |
| batch_037_b.csv | 0 | 7 | 0 | 2 | 1 |
| batch_038_a.csv | 0 | 8 | 0 | 1 | 1 |
| batch_051_a.csv | 0 | 8 | 0 | 0 | 2 |
| batch_051_b.csv | 0 | 6 | 0 | 1 | 3 |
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
| batch_058_b.csv | 1 | 6 | 0 | 1 | 2 |
| batch_059_a.csv | 0 | 6 | 0 | 2 | 2 |
| batch_059_b.csv | 1 | 6 | 0 | 2 | 1 |
| batch_060_a.csv | 0 | 5 | 0 | 0 | 5 |
| batch_060_b.csv | 0 | 9 | 0 | 0 | 1 |
| batch_061_a.csv | 0 | 8 | 0 | 2 | 0 |
| batch_061_b.csv | 0 | 7 | 0 | 2 | 1 |
| batch_062_a.csv | 1 | 0 | 0 | 2 | 7 |

Previews of this run (kept boxes in magenta, grey = neutralised): commons_1084183, inat_167717566, inat_173865093, inat_175127124, inat_179627640, inat_223232085, inat_233299392, inat_233299399, inat_306368490, inat_324457656, inat_403317460, inat_528020283, inat_558617258, inat_661195369, inat_661196177, inat_738401823
