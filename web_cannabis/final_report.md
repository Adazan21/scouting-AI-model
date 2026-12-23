# Web cannabis: verdicts -> training data

Verdict files read: 150 of 150 expected; photos with a usable verdict: 1499 of 1500.

Options: --cluster keep --partial islands --round2.

Round 2 (320 photos in combined.json): -> positive 271, -> skip 49, full 309, partial 11.

## Categories

| category | photos | boxes |
|---|---|---|
| train full positives | 327 | 12064 |
| train island positives | 0 | 0 |
| train negatives | 697 | 0 |
| held-out positives, complete truth | 10 | 311 |
| held-out positives, partial truth | 16 | 523 |
| held-out negatives | 126 | 0 |

Full positive = coverage complete, or most with missed regions given (uncertain areas greyed). Island positive = coverage partial, or most without missed regions: everything is grey except a window round each kept box (pad 35% of the box's longer side, at least 12 px).

## Photos per decision

| decision | photos |
|---|---|
| train positive | 327 |
| train negative | 697 |
| held out positive | 26 |
| held out negative | 126 |
| skipped | 323 |

Photo verdicts given by the reviewers: female_or_no_sacs 805, male_sacs_visible 429, not_cannabis_or_unusable 21, unclear 244

Files written: held-out linked 152, train greyed 327, train linked 697

By source tier:

| tier | train pos | train neg | held pos | held neg | skipped |
|---|---|---|---|---|---|
| budding | 27 | 48 | 2 | 11 | 34 |
| commons | 6 | 1 | 1 | 0 | 1 |
| flowering | 85 | 129 | 9 | 22 | 70 |
| male | 161 | 24 | 14 | 4 | 57 |
| other | 48 | 495 | 0 | 89 | 161 |

## Boxes kept

- training positives: 12064 boxes on 327 photos
- of these, 2033 carry the reviewer note `cluster` (one box over 2-3 sacs)
- duplicates merged (IoU > 0.6): 6
- real_sac boxes that enclosed other kept boxes and were greyed instead of kept (clump boxes): 673
- real_sac boxes dropped because they lie inside one larger kept box: 36
- held-out positives: 834 boxes on 26 photos
- coverage tag of training positives: round2-full 265, most 51, round2-partial 6, complete 5 (`missing` is treated as `most`)

## Box size (longer side, px, at the training-copy scale)

| px | boxes |
|---|---|
| 0-8 | 4 |
| 8-16 | 1428 |
| 16-32 | 4753 |
| 32-64 | 4262 |
| 64-128 | 1275 |
| 128-256 | 326 |
| 256-... | 16 |

median 31 px, 5th-95th percentile 13-100 px

## Greyed area (training positives)

- photos with any grey: 327 of 327
- grey regions by origin: grey_region 7427, candidate unclear 4736, round-1 unclear box 4548, unclear box 675, clump box 476, unreviewed box 421, cluster box 197, missed region 115, unfinished tile 10
- share of the image greyed, among those: median 9.1%, mean 13.3%, 90th percentile 32.3%, max 44.6%
- photos by greyed share: 0%-5%: 99, 5%-15%: 115, 15%-30%: 73, 30%-45%: 40

## Skipped photos (323)

| reason | photos |
|---|---|
| photo verdict unclear | 244 |
| round 2: no label left | 27 |
| round 2: greyed area  the image (> 45%) | 22 |
| islands: visible area  the image (< 0.5%) | 19 |
| male sacs visible but no real_sac box (no labels) | 5 |
| NoDerivatives licence: photo would have to be greyed | 2 |
| inconsistent: verdict not_cannabis_or_unusable but  box(es) | 2 |
| unreviewed (> 60%) | 1 |
| unusable image | 1 |

| photo | verdict file | reason |
|---|---|---|
| commons_151276109 | batch_001_a.csv | round 2: no label left |
| inat_12485748 | batch_036_a.csv | photo verdict unclear |
| inat_145188537 | batch_012_a.csv | round 2: no label left |
| inat_150485065 | batch_011_b.csv | round 2: no label left |
| inat_151543402 | batch_028_a.csv | photo verdict unclear |
| inat_151798586 | batch_028_a.csv | photo verdict unclear |
| inat_154619875 | batch_011_b.csv | photo verdict unclear |
| inat_157174285 | batch_027_b.csv | photo verdict unclear |
| inat_1674902 | batch_014_a.csv | islands: visible area 0.18% of the image (< 0.5%) |
| inat_167531862 | batch_027_b.csv | photo verdict unclear |
| inat_168062312 | batch_027_a.csv | photo verdict unclear |
| inat_168064645 | batch_035_a.csv | photo verdict unclear |
| inat_168089774 | batch_011_a.csv | round 2: greyed area 46% of the image (> 45%) |
| inat_169180226 | batch_011_a.csv | photo verdict unclear |
| inat_169474323 | batch_027_a.csv | round 2: greyed area 51% of the image (> 45%) |
| inat_169722467 | batch_027_a.csv | photo verdict unclear |
| inat_171055906 | batch_026_b.csv | photo verdict unclear |
| inat_172143617 | batch_026_a.csv | photo verdict unclear |
| inat_172275672 | batch_011_a.csv | round 2: greyed area 78% of the image (> 45%) |
| inat_174117207 | batch_026_a.csv | photo verdict unclear |
| inat_175127127 | batch_026_a.csv | round 2: greyed area 46% of the image (> 45%) |
| inat_179502834 | batch_025_b.csv | photo verdict unclear |
| inat_179503447 | batch_025_b.csv | photo verdict unclear |
| inat_179583549 | batch_010_b.csv | photo verdict unclear |
| inat_179583647 | batch_010_b.csv | round 2: greyed area 54% of the image (> 45%) |
| inat_181465427 | batch_025_b.csv | photo verdict unclear |
| inat_184309415 | batch_010_b.csv | round 2: no label left |
| inat_190562451 | batch_010_a.csv | round 2: no label left |
| inat_195347367 | batch_009_b.csv | photo verdict unclear |
| inat_195347372 | batch_010_a.csv | photo verdict unclear |
| inat_195347377 | batch_010_a.csv | photo verdict unclear |
| inat_195347380 | batch_010_a.csv | photo verdict unclear |
| inat_21069930 | batch_013_b.csv | round 2: no label left |
| inat_21107148 | batch_013_b.csv | islands: visible area 0.25% of the image (< 0.5%) |
| inat_213826045 | batch_009_b.csv | photo verdict unclear |
| inat_214294514 | batch_034_b.csv | photo verdict unclear |
| inat_218774433 | batch_009_b.csv | photo verdict unclear |
| inat_221882614 | batch_025_a.csv | round 2: greyed area 46% of the image (> 45%) |
| inat_223232523 | batch_009_a.csv | round 2: greyed area 46% of the image (> 45%) |
| inat_223403713 | batch_009_a.csv | photo verdict unclear |
| inat_224865729 | batch_008_b.csv | round 2: no label left |
| inat_22528475 | batch_013_b.csv | round 2: greyed area 71% of the image (> 45%) |
| inat_229850667 | batch_024_b.csv | photo verdict unclear |
| inat_229850684 | batch_024_b.csv | photo verdict unclear |
| inat_233437040 | batch_008_b.csv | NoDerivatives licence: photo would have to be greyed |
| inat_233437058 | batch_008_b.csv | NoDerivatives licence: photo would have to be greyed |
| inat_234330500 | batch_024_b.csv | photo verdict unclear |
| inat_245156285 | batch_034_b.csv | inconsistent: verdict not_cannabis_or_unusable but 4 real_sac box(es) |
| inat_245156302 | batch_034_b.csv | inconsistent: verdict not_cannabis_or_unusable but 8 real_sac box(es) |
| inat_260128048 | batch_025_a.csv | photo verdict unclear |
| inat_267298252 | batch_008_a.csv | islands: visible area 0.07% of the image (< 0.5%) |
| inat_289009383 | batch_024_a.csv | photo verdict unclear |
| inat_289590876 | batch_024_a.csv | round 2: no label left |
| inat_292813907 | batch_034_b.csv | photo verdict unclear |
| inat_295117409 | batch_024_a.csv | islands: visible area 0.06% of the image (< 0.5%) |
| inat_295117535 | batch_024_a.csv | 155/225 boxes unreviewed (> 60%) |
| inat_297406168 | batch_023_b.csv | photo verdict unclear |
| inat_299056586 | batch_023_b.csv | photo verdict unclear |
| inat_299056595 | batch_023_b.csv | round 2: no label left |
| inat_300902950 | batch_034_b.csv | photo verdict unclear |
| inat_301668830 | batch_007_b.csv | islands: visible area 0.49% of the image (< 0.5%) |
| inat_303328490 | batch_023_a.csv | photo verdict unclear |
| inat_305527770 | batch_023_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_306369171 | batch_023_a.csv | photo verdict unclear |
| inat_309517951 | batch_007_a.csv | photo verdict unclear |
| inat_309599561 | batch_007_a.csv | round 2: no label left |
| inat_310535358 | batch_022_b.csv | islands: visible area 0.11% of the image (< 0.5%) |
| inat_310535411 | batch_022_b.csv | islands: visible area 0.01% of the image (< 0.5%) |
| inat_31373124 | batch_029_b.csv | photo verdict unclear |
| inat_31373134 | batch_030_a.csv | photo verdict unclear |
| inat_31373136 | batch_030_a.csv | photo verdict unclear |
| inat_315616854 | batch_034_a.csv | photo verdict unclear |
| inat_315812901 | batch_034_a.csv | photo verdict unclear |
| inat_316158168 | batch_007_a.csv | round 2: no label left |
| inat_316289787 | batch_022_b.csv | photo verdict unclear |
| inat_317084506 | batch_034_a.csv | photo verdict unclear |
| inat_317419689 | batch_022_a.csv | photo verdict unclear |
| inat_317499556 | batch_006_b.csv | islands: visible area 0.18% of the image (< 0.5%) |
| inat_317499568 | batch_007_a.csv | photo verdict unclear |
| inat_317871403 | batch_033_b.csv | photo verdict unclear |
| inat_317871463 | batch_033_b.csv | photo verdict unclear |
| inat_319875089 | batch_022_a.csv | photo verdict unclear |
| inat_319875118 | batch_022_a.csv | photo verdict unclear |
| inat_323132721 | batch_006_b.csv | islands: visible area 0.35% of the image (< 0.5%) |
| inat_325137447 | batch_021_b.csv | photo verdict unclear |
| inat_328455614 | batch_033_b.csv | photo verdict unclear |
| inat_34819791 | batch_029_b.csv | photo verdict unclear |
| inat_359298115 | batch_006_a.csv | photo verdict unclear |
| inat_389366224 | batch_033_a.csv | photo verdict unclear |
| inat_396393483 | batch_006_a.csv | photo verdict unclear |
| inat_396393501 | batch_006_a.csv | photo verdict unclear |
| inat_402909177 | batch_005_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_409828273 | batch_005_a.csv | round 2: greyed area 55% of the image (> 45%) |
| inat_409828949 | batch_005_a.csv | round 2: greyed area 47% of the image (> 45%) |
| inat_409828957 | batch_005_a.csv | round 2: greyed area 62% of the image (> 45%) |
| inat_418640773 | batch_005_a.csv | photo verdict unclear |
| inat_423395030 | batch_020_b.csv | photo verdict unclear |
| inat_423395158 | batch_020_b.csv | photo verdict unclear |
| inat_423395270 | batch_020_b.csv | photo verdict unclear |
| inat_428325820 | batch_020_a.csv | photo verdict unclear |
| inat_431201732 | batch_033_a.csv | round 2: no label left |
| inat_432912978 | batch_020_a.csv | photo verdict unclear |
| inat_43302713 | batch_029_b.csv | photo verdict unclear |
| inat_434820130 | batch_020_a.csv | photo verdict unclear |
| inat_434820286 | batch_020_a.csv | photo verdict unclear |
| inat_438544784 | batch_004_b.csv | round 2: greyed area 49% of the image (> 45%) |
| inat_457371184 | batch_013_b.csv | photo verdict unclear |
| inat_462301876 | batch_032_b.csv | photo verdict unclear |
| inat_462301891 | batch_032_b.csv | photo verdict unclear |
| inat_463289992 | batch_032_b.csv | islands: visible area 0.14% of the image (< 0.5%) |
| inat_46421117 | batch_036_a.csv | islands: visible area 0.37% of the image (< 0.5%) |
| inat_507387147 | batch_032_b.csv | photo verdict unclear |
| inat_538792704 | batch_019_b.csv | photo verdict unclear |
| inat_546891188 | batch_018_b.csv | photo verdict unclear |
| inat_546891243 | batch_018_b.csv | photo verdict unclear |
| inat_546891288 | batch_019_a.csv | round 2: greyed area 48% of the image (> 45%) |
| inat_548638986 | batch_004_a.csv | round 2: greyed area 59% of the image (> 45%) |
| inat_549339447 | batch_018_b.csv | photo verdict unclear |
| inat_549339500 | batch_018_b.csv | photo verdict unclear |
| inat_550596986 | batch_018_b.csv | photo verdict unclear |
| inat_555549475 | batch_031_b.csv | photo verdict unclear |
| inat_556838820 | batch_031_b.csv | photo verdict unclear |
| inat_556838855 | batch_031_b.csv | photo verdict unclear |
| inat_556839328 | batch_004_a.csv | round 2: greyed area 53% of the image (> 45%) |
| inat_558617211 | batch_003_b.csv | round 2: greyed area 54% of the image (> 45%) |
| inat_559801934 | batch_031_b.csv | islands: visible area 0.19% of the image (< 0.5%) |
| inat_559801960 | batch_031_b.csv | photo verdict unclear |
| inat_560229987 | batch_018_a.csv | photo verdict unclear |
| inat_564734988 | batch_003_b.csv | photo verdict unclear |
| inat_564735020 | batch_003_b.csv | photo verdict unclear |
| inat_564735059 | batch_003_b.csv | photo verdict unclear |
| inat_564735088 | batch_003_b.csv | photo verdict unclear |
| inat_594762113 | batch_003_a.csv | photo verdict unclear |
| inat_594762182 | batch_003_a.csv | photo verdict unclear |
| inat_594762223 | batch_003_a.csv | round 2: greyed area 56% of the image (> 45%) |
| inat_596391445 | batch_031_a.csv | photo verdict unclear |
| inat_608221121 | batch_003_a.csv | photo verdict unclear |
| inat_628064531 | batch_003_a.csv | round 2: no label left |
| inat_678734890 | batch_017_b.csv | photo verdict unclear |
| inat_688303052 | batch_031_a.csv | photo verdict unclear |
| inat_697656766 | batch_031_a.csv | round 2: no label left |
| inat_709920046 | batch_017_a.csv | photo verdict unclear |
| inat_717799141 | batch_030_b.csv | photo verdict unclear |
| inat_718994002 | batch_002_a.csv | round 2: greyed area 45% of the image (> 45%) |
| inat_723755097 | batch_002_a.csv | photo verdict unclear |
| inat_727388756 | batch_075_b.csv | photo verdict unclear |
| inat_727488963 | batch_075_b.csv | round 2: no label left |
| inat_727490552 | batch_075_b.csv | photo verdict unclear |
| inat_727509439 | batch_075_b.csv | photo verdict unclear |
| inat_727509510 | batch_075_b.csv | photo verdict unclear |
| inat_727993094 | batch_074_b.csv | photo verdict unclear |
| inat_728536640 | batch_074_a.csv | photo verdict unclear |
| inat_728554460 | batch_074_a.csv | photo verdict unclear |
| inat_728789117 | batch_073_b.csv | round 2: greyed area 61% of the image (> 45%) |
| inat_728837287 | batch_073_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_729419754 | batch_073_b.csv | photo verdict unclear |
| inat_729644467 | batch_073_a.csv | photo verdict unclear |
| inat_729970983 | batch_072_b.csv | photo verdict unclear |
| inat_730016412 | batch_072_a.csv | photo verdict unclear |
| inat_730074017 | batch_072_a.csv | photo verdict unclear |
| inat_730165313 | batch_072_a.csv | photo verdict unclear |
| inat_730312757 | batch_072_a.csv | photo verdict unclear |
| inat_730312758 | batch_072_a.csv | photo verdict unclear |
| inat_730401767 | batch_071_b.csv | photo verdict unclear |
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
| inat_732201030 | batch_069_a.csv | photo verdict unclear |
| inat_732343872 | batch_069_a.csv | photo verdict unclear |
| inat_732383796 | batch_069_a.csv | photo verdict unclear |
| inat_732458631 | batch_068_b.csv | round 2: greyed area 58% of the image (> 45%) |
| inat_732637413 | batch_068_b.csv | photo verdict unclear |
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
| inat_735454172 | batch_065_b.csv | photo verdict unclear |
| inat_735532908 | batch_065_a.csv | photo verdict unclear |
| inat_736147478 | batch_064_b.csv | photo verdict unclear |
| inat_736147540 | batch_064_b.csv | male sacs visible but no real_sac box (no labels) |
| inat_736392832 | batch_064_a.csv | photo verdict unclear |
| inat_736392879 | batch_064_b.csv | photo verdict unclear |
| inat_736557733 | batch_064_a.csv | photo verdict unclear |
| inat_736583782 | batch_064_a.csv | photo verdict unclear |
| inat_736725210 | batch_064_a.csv | photo verdict unclear |
| inat_736725336 | batch_063_b.csv | photo verdict unclear |
| inat_736888789 | batch_030_b.csv | photo verdict unclear |
| inat_737011436 | batch_063_b.csv | photo verdict unclear |
| inat_737011611 | batch_063_a.csv | photo verdict unclear |
| inat_737507309 | batch_063_a.csv | islands: visible area 0.05% of the image (< 0.5%) |
| inat_737673898 | batch_062_b.csv | photo verdict unclear |
| inat_738355563 | batch_062_b.csv | photo verdict unclear |
| inat_738401759 | batch_062_a.csv | photo verdict unclear |
| inat_738807895 | batch_062_a.csv | photo verdict unclear |
| inat_739222034 | batch_062_a.csv | photo verdict unclear |
| inat_739299817 | batch_062_a.csv | photo verdict unclear |
| inat_739299825 | batch_062_a.csv | photo verdict unclear |
| inat_73969450 | batch_029_b.csv | photo verdict unclear |
| inat_739984682 | batch_016_a.csv | photo verdict unclear |
| inat_740030088 | batch_061_b.csv | photo verdict unclear |
| inat_740383645 | batch_060_b.csv | photo verdict unclear |
| inat_740559190 | batch_060_a.csv | islands: visible area 0.40% of the image (< 0.5%) |
| inat_740559220 | batch_060_a.csv | islands: visible area 0.12% of the image (< 0.5%) |
| inat_740686326 | batch_060_a.csv | photo verdict unclear |
| inat_741249295 | batch_059_b.csv | round 2: no label left |
| inat_741487510 | batch_059_a.csv | photo verdict unclear |
| inat_741528686 | batch_059_a.csv | photo verdict unclear |
| inat_742072058 | batch_058_b.csv | photo verdict unclear |
| inat_742135475 | batch_016_a.csv | photo verdict unclear |
| inat_742135503 | batch_016_a.csv | photo verdict unclear |
| inat_742135559 | batch_016_a.csv | photo verdict unclear |
| inat_742135700 | batch_016_a.csv | photo verdict unclear |
| inat_742135714 | batch_016_a.csv | photo verdict unclear |
| inat_742209313 | batch_058_a.csv | photo verdict unclear |
| inat_743231763 | batch_057_a.csv | round 2: no label left |
| inat_743670659 | batch_057_a.csv | photo verdict unclear |
| inat_743757805 | batch_056_b.csv | photo verdict unclear |
| inat_743943687 | batch_056_b.csv | photo verdict unclear |
| inat_744087922 | batch_056_a.csv | photo verdict unclear |
| inat_744557669 | batch_055_b.csv | islands: visible area 0.12% of the image (< 0.5%) |
| inat_744801313 | batch_055_b.csv | photo verdict unclear |
| inat_745311321 | batch_055_a.csv | photo verdict unclear |
| inat_745311383 | batch_055_a.csv | male sacs visible but no real_sac box (no labels) |
| inat_745450303 | batch_055_a.csv | photo verdict unclear |
| inat_746279163 | batch_054_b.csv | photo verdict unclear |
| inat_747025965 | batch_015_a.csv | round 2: no label left |
| inat_747025972 | batch_015_a.csv | round 2: no label left |
| inat_747026297 | batch_054_a.csv | photo verdict unclear |
| inat_747221967 | batch_053_b.csv | photo verdict unclear |
| inat_748083702 | batch_053_b.csv | photo verdict unclear |
| inat_748268228 | batch_053_b.csv | photo verdict unclear |
| inat_748453757 | batch_053_a.csv | photo verdict unclear |
| inat_748560041 | batch_053_a.csv | photo verdict unclear |
| inat_749210329 | batch_052_b.csv | photo verdict unclear |
| inat_749538359 | batch_052_a.csv | photo verdict unclear |
| inat_750003899 | batch_051_b.csv | round 2: greyed area 51% of the image (> 45%) |
| inat_750003999 | batch_051_b.csv | round 2: greyed area 57% of the image (> 45%) |
| inat_750111711 | batch_051_b.csv | photo verdict unclear |
| inat_750407458 | batch_051_a.csv | photo verdict unclear |
| inat_750797036 | batch_051_a.csv | photo verdict unclear |
| inat_750997453 | batch_050_b.csv | photo verdict unclear |
| inat_751571609 | batch_050_b.csv | photo verdict unclear |
| inat_751727780 | batch_050_b.csv | photo verdict unclear |
| inat_751768558 | batch_014_b.csv | photo verdict unclear |
| inat_751814099 | batch_050_a.csv | photo verdict unclear |
| inat_752216555 | batch_050_a.csv | photo verdict unclear |
| inat_753236608 | batch_049_b.csv | round 2: no label left |
| inat_753405358 | batch_049_a.csv | photo verdict unclear |
| inat_755053556 | batch_048_b.csv | photo verdict unclear |
| inat_755112555 | batch_048_b.csv | photo verdict unclear |
| inat_755336479 | batch_048_a.csv | photo verdict unclear |
| inat_755460672 | batch_047_b.csv | round 2: no label left |
| inat_755523359 | batch_047_b.csv | photo verdict unclear |
| inat_755523392 | batch_047_b.csv | photo verdict unclear |
| inat_756656099 | batch_047_a.csv | photo verdict unclear |
| inat_756656120 | batch_047_a.csv | photo verdict unclear |
| inat_756736447 | batch_047_a.csv | photo verdict unclear |
| inat_756754077 | batch_047_a.csv | photo verdict unclear |
| inat_757025618 | batch_046_b.csv | round 2: no label left |
| inat_757086301 | batch_046_b.csv | photo verdict unclear |
| inat_757462820 | batch_046_b.csv | photo verdict unclear |
| inat_757463222 | batch_046_b.csv | round 2: no label left |
| inat_759265969 | batch_046_a.csv | photo verdict unclear |
| inat_760240571 | batch_045_b.csv | photo verdict unclear |
| inat_760240573 | batch_045_b.csv | photo verdict unclear |
| inat_760418750 | batch_045_b.csv | photo verdict unclear |
| inat_760418751 | batch_045_b.csv | photo verdict unclear |
| inat_761206376 | batch_045_a.csv | photo verdict unclear |
| inat_761206415 | batch_045_a.csv | photo verdict unclear |
| inat_761649992 | batch_044_b.csv | photo verdict unclear |
| inat_761650017 | batch_044_b.csv | photo verdict unclear |
| inat_762348521 | batch_044_a.csv | photo verdict unclear |
| inat_763445755 | batch_043_a.csv | photo verdict unclear |
| inat_763834759 | batch_043_a.csv | photo verdict unclear |
| inat_764554867 | batch_043_a.csv | photo verdict unclear |
| inat_765266336 | batch_042_b.csv | photo verdict unclear |
| inat_76549048 | batch_035_b.csv | islands: visible area 0.11% of the image (< 0.5%) |
| inat_76549096 | batch_035_b.csv | islands: visible area 0.38% of the image (< 0.5%) |
| inat_765943936 | batch_042_a.csv | photo verdict unclear |
| inat_765944025 | batch_042_a.csv | photo verdict unclear |
| inat_766280451 | batch_041_b.csv | photo verdict unclear |
| inat_766296715 | batch_041_b.csv | photo verdict unclear |
| inat_767440487 | batch_041_b.csv | photo verdict unclear |
| inat_768309819 | batch_041_a.csv | round 2: no label left |
| inat_769302704 | batch_040_a.csv | photo verdict unclear |
| inat_769948860 | batch_039_b.csv | round 2: no label left |
| inat_770452414 | batch_039_b.csv | round 2: no label left |
| inat_770831204 | batch_039_b.csv | photo verdict unclear |
| inat_771820679 | batch_039_a.csv | unusable image (note: coverage=none; herbarium sheet with pressed specimen and handwriting; handwritin) |
| inat_772974380 | batch_038_a.csv | photo verdict unclear |
| inat_775850339 | batch_036_b.csv | photo verdict unclear |
| inat_775955854 | batch_036_b.csv | photo verdict unclear |
| inat_776264665 | batch_036_b.csv | photo verdict unclear |
| inat_776265507 | batch_036_b.csv | islands: visible area 0.00% of the image (< 0.5%) |
| inat_776269581 | batch_036_b.csv | photo verdict unclear |
| inat_776512355 | batch_036_b.csv | round 2: no label left |
| inat_776773808 | batch_036_a.csv | photo verdict unclear |
| inat_776773847 | batch_036_a.csv | photo verdict unclear |
| inat_98740794 | batch_035_b.csv | photo verdict unclear |

## Verdict files missing (0 of 150)

none

Photos without any verdict: 1

inat_52484804

## Parse problems (1)

- WARNING inat_761949408 appears in batch_044_b.csv and batch_044_a.csv: the later file (batch_044_a.csv) is kept

## Per verdict file

| file | train pos | train neg | held pos | held neg | skipped |
|---|---|---|---|---|---|
| batch_001_a.csv | 6 | 2 | 1 | 0 | 1 |
| batch_001_b.csv | 9 | 1 | 0 | 0 | 0 |
| batch_002_a.csv | 6 | 2 | 0 | 0 | 2 |
| batch_002_b.csv | 8 | 2 | 0 | 0 | 0 |
| batch_003_a.csv | 4 | 1 | 0 | 0 | 5 |
| batch_003_b.csv | 4 | 0 | 1 | 0 | 5 |
| batch_004_a.csv | 8 | 0 | 0 | 0 | 2 |
| batch_004_b.csv | 7 | 1 | 1 | 0 | 1 |
| batch_005_a.csv | 5 | 0 | 1 | 0 | 4 |
| batch_005_b.csv | 7 | 0 | 2 | 0 | 1 |
| batch_006_a.csv | 7 | 0 | 0 | 0 | 3 |
| batch_006_b.csv | 4 | 3 | 1 | 0 | 2 |
| batch_007_a.csv | 5 | 0 | 1 | 0 | 4 |
| batch_007_b.csv | 7 | 0 | 1 | 1 | 1 |
| batch_008_a.csv | 7 | 0 | 2 | 0 | 1 |
| batch_008_b.csv | 4 | 2 | 1 | 0 | 3 |
| batch_009_a.csv | 8 | 0 | 0 | 0 | 2 |
| batch_009_b.csv | 4 | 3 | 0 | 0 | 3 |
| batch_010_a.csv | 6 | 0 | 0 | 0 | 4 |
| batch_010_b.csv | 6 | 1 | 0 | 0 | 3 |
| batch_011_a.csv | 7 | 0 | 0 | 0 | 3 |
| batch_011_b.csv | 6 | 2 | 0 | 0 | 2 |
| batch_012_a.csv | 6 | 1 | 2 | 0 | 1 |
| batch_012_b.csv | 7 | 3 | 0 | 0 | 0 |
| batch_013_a.csv | 9 | 0 | 0 | 0 | 0 |
| batch_013_b.csv | 5 | 0 | 1 | 0 | 4 |
| batch_014_a.csv | 5 | 1 | 0 | 3 | 1 |
| batch_014_b.csv | 2 | 4 | 0 | 3 | 1 |
| batch_015_a.csv | 0 | 6 | 0 | 2 | 2 |
| batch_015_b.csv | 0 | 7 | 0 | 3 | 0 |
| batch_016_a.csv | 0 | 1 | 0 | 1 | 8 |
| batch_016_b.csv | 4 | 3 | 0 | 3 | 0 |
| batch_017_a.csv | 7 | 2 | 0 | 0 | 1 |
| batch_017_b.csv | 6 | 3 | 0 | 0 | 1 |
| batch_018_a.csv | 1 | 3 | 0 | 5 | 1 |
| batch_018_b.csv | 4 | 0 | 1 | 0 | 5 |
| batch_019_a.csv | 6 | 0 | 1 | 2 | 1 |
| batch_019_b.csv | 6 | 1 | 2 | 0 | 1 |
| batch_020_a.csv | 0 | 6 | 0 | 0 | 4 |
| batch_020_b.csv | 7 | 0 | 0 | 0 | 3 |
| batch_021_a.csv | 4 | 5 | 1 | 0 | 0 |
| batch_021_b.csv | 0 | 9 | 0 | 0 | 1 |
| batch_022_a.csv | 0 | 7 | 0 | 0 | 3 |
| batch_022_b.csv | 2 | 4 | 1 | 0 | 3 |
| batch_023_a.csv | 4 | 2 | 0 | 1 | 3 |
| batch_023_b.csv | 3 | 4 | 0 | 0 | 3 |
| batch_024_a.csv | 2 | 2 | 2 | 0 | 4 |
| batch_024_b.csv | 2 | 5 | 0 | 0 | 3 |
| batch_025_a.csv | 8 | 0 | 0 | 0 | 2 |
| batch_025_b.csv | 1 | 6 | 0 | 0 | 3 |
| batch_026_a.csv | 3 | 4 | 0 | 0 | 3 |
| batch_026_b.csv | 0 | 9 | 0 | 0 | 1 |
| batch_027_a.csv | 4 | 3 | 0 | 0 | 3 |
| batch_027_b.csv | 0 | 8 | 0 | 0 | 2 |
| batch_028_a.csv | 1 | 5 | 1 | 1 | 2 |
| batch_028_b.csv | 3 | 7 | 0 | 0 | 0 |
| batch_029_a.csv | 2 | 7 | 0 | 1 | 0 |
| batch_029_b.csv | 3 | 3 | 0 | 0 | 4 |
| batch_030_a.csv | 1 | 5 | 0 | 2 | 2 |
| batch_030_b.csv | 1 | 6 | 0 | 1 | 2 |
| batch_031_a.csv | 4 | 1 | 2 | 0 | 3 |
| batch_031_b.csv | 1 | 4 | 0 | 0 | 5 |
| batch_032_a.csv | 2 | 8 | 0 | 0 | 0 |
| batch_032_b.csv | 2 | 3 | 0 | 1 | 4 |
| batch_033_a.csv | 4 | 2 | 0 | 2 | 2 |
| batch_033_b.csv | 2 | 5 | 0 | 0 | 3 |
| batch_034_a.csv | 0 | 4 | 0 | 3 | 3 |
| batch_034_b.csv | 3 | 2 | 0 | 0 | 5 |
| batch_035_a.csv | 3 | 4 | 0 | 2 | 1 |
| batch_035_b.csv | 4 | 2 | 0 | 0 | 4 |
| batch_036_a.csv | 0 | 5 | 0 | 1 | 4 |
| batch_036_b.csv | 0 | 4 | 0 | 0 | 6 |
| batch_037_a.csv | 0 | 9 | 0 | 1 | 0 |
| batch_037_b.csv | 1 | 7 | 0 | 2 | 0 |
| batch_038_a.csv | 0 | 8 | 0 | 1 | 1 |
| batch_038_b.csv | 0 | 8 | 0 | 2 | 0 |
| batch_039_a.csv | 1 | 8 | 0 | 0 | 1 |
| batch_039_b.csv | 2 | 5 | 0 | 0 | 3 |
| batch_040_a.csv | 1 | 6 | 0 | 2 | 1 |
| batch_040_b.csv | 0 | 10 | 0 | 0 | 0 |
| batch_041_a.csv | 1 | 8 | 0 | 0 | 1 |
| batch_041_b.csv | 0 | 7 | 0 | 0 | 3 |
| batch_042_a.csv | 0 | 5 | 0 | 3 | 2 |
| batch_042_b.csv | 0 | 7 | 0 | 2 | 1 |
| batch_043_a.csv | 0 | 6 | 0 | 1 | 3 |
| batch_043_b.csv | 0 | 8 | 0 | 2 | 0 |
| batch_044_a.csv | 2 | 6 | 0 | 2 | 1 |
| batch_044_b.csv | 0 | 7 | 0 | 0 | 2 |
| batch_045_a.csv | 0 | 8 | 0 | 0 | 2 |
| batch_045_b.csv | 1 | 5 | 0 | 0 | 4 |
| batch_046_a.csv | 0 | 6 | 0 | 3 | 1 |
| batch_046_b.csv | 0 | 6 | 0 | 0 | 4 |
| batch_047_a.csv | 0 | 6 | 0 | 0 | 4 |
| batch_047_b.csv | 0 | 6 | 0 | 1 | 3 |
| batch_048_a.csv | 4 | 5 | 0 | 0 | 1 |
| batch_048_b.csv | 0 | 8 | 0 | 0 | 2 |
| batch_049_a.csv | 1 | 8 | 0 | 0 | 1 |
| batch_049_b.csv | 2 | 6 | 0 | 1 | 1 |
| batch_050_a.csv | 0 | 6 | 0 | 2 | 2 |
| batch_050_b.csv | 1 | 4 | 0 | 2 | 3 |
| batch_051_a.csv | 0 | 8 | 0 | 0 | 2 |
| batch_051_b.csv | 0 | 6 | 0 | 1 | 3 |
| batch_052_a.csv | 1 | 6 | 0 | 2 | 1 |
| batch_052_b.csv | 0 | 7 | 0 | 2 | 1 |
| batch_053_a.csv | 2 | 5 | 0 | 1 | 2 |
| batch_053_b.csv | 0 | 5 | 0 | 2 | 3 |
| batch_054_a.csv | 0 | 7 | 0 | 2 | 1 |
| batch_054_b.csv | 0 | 8 | 0 | 1 | 1 |
| batch_055_a.csv | 0 | 7 | 0 | 0 | 3 |
| batch_055_b.csv | 0 | 6 | 0 | 2 | 2 |
| batch_056_a.csv | 0 | 9 | 0 | 0 | 1 |
| batch_056_b.csv | 3 | 2 | 0 | 3 | 2 |
| batch_057_a.csv | 0 | 7 | 0 | 1 | 2 |
| batch_057_b.csv | 1 | 8 | 0 | 1 | 0 |
| batch_058_a.csv | 0 | 8 | 0 | 1 | 1 |
| batch_058_b.csv | 2 | 6 | 0 | 1 | 1 |
| batch_059_a.csv | 0 | 6 | 0 | 2 | 2 |
| batch_059_b.csv | 1 | 6 | 0 | 2 | 1 |
| batch_060_a.csv | 2 | 5 | 0 | 0 | 3 |
| batch_060_b.csv | 0 | 9 | 0 | 0 | 1 |
| batch_061_a.csv | 0 | 8 | 0 | 2 | 0 |
| batch_061_b.csv | 0 | 7 | 0 | 2 | 1 |
| batch_062_a.csv | 3 | 0 | 0 | 2 | 5 |
| batch_062_b.csv | 0 | 7 | 0 | 1 | 2 |
| batch_063_a.csv | 2 | 6 | 0 | 0 | 2 |
| batch_063_b.csv | 1 | 6 | 0 | 1 | 2 |
| batch_064_a.csv | 0 | 5 | 0 | 1 | 4 |
| batch_064_b.csv | 0 | 2 | 0 | 5 | 3 |
| batch_065_a.csv | 0 | 9 | 0 | 0 | 1 |
| batch_065_b.csv | 2 | 5 | 0 | 2 | 1 |
| batch_066_a.csv | 0 | 9 | 0 | 1 | 0 |
| batch_066_b.csv | 0 | 6 | 0 | 1 | 3 |
| batch_067_a.csv | 0 | 6 | 0 | 2 | 2 |
| batch_067_b.csv | 0 | 6 | 0 | 2 | 2 |
| batch_068_a.csv | 0 | 6 | 0 | 1 | 3 |
| batch_068_b.csv | 1 | 5 | 0 | 0 | 4 |
| batch_069_a.csv | 0 | 5 | 0 | 2 | 3 |
| batch_069_b.csv | 1 | 4 | 0 | 0 | 5 |
| batch_070_a.csv | 0 | 5 | 0 | 0 | 5 |
| batch_070_b.csv | 1 | 8 | 0 | 0 | 1 |
| batch_071_a.csv | 0 | 7 | 0 | 0 | 3 |
| batch_071_b.csv | 2 | 5 | 0 | 0 | 3 |
| batch_072_a.csv | 2 | 3 | 0 | 0 | 5 |
| batch_072_b.csv | 1 | 6 | 0 | 2 | 1 |
| batch_073_a.csv | 0 | 9 | 0 | 0 | 1 |
| batch_073_b.csv | 1 | 3 | 0 | 3 | 3 |
| batch_074_a.csv | 0 | 7 | 0 | 1 | 2 |
| batch_074_b.csv | 1 | 6 | 0 | 2 | 1 |
| batch_075_a.csv | 1 | 5 | 0 | 4 | 0 |
| batch_075_b.csv | 0 | 5 | 0 | 0 | 5 |

Previews of this run (kept boxes in magenta, grey = neutralised): inat_150485406, inat_184309420, inat_223403674, inat_31149092, inat_394761140, inat_403317559, inat_417478092, inat_542654940, inat_553350328, inat_574666175, inat_651408976, inat_723755107, inat_728774671, inat_73508465, inat_737011877, inat_762173505
