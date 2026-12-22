# pollen detection v6: build report

Built by `scripts/build_v6.py --neg2 1500 --pasted 1000 --field 0 --field-tiles 400 --leak-policy keep-train`. 7944 files hard-linked, 0 copied.

## Images per source

| source | images | with sacs | empty | boxes |
|---|---:|---:|---:|---:|
| train: real | 1451 | 449 | 1002 | 1745 |
| train: far | 853 | 853 | 0 | 3098 |
| train: neg_v5 | 691 | 0 | 691 | 0 |
| train: neg2 | 1500 | 0 | 1500 | 0 |
| train: field | 0 | 0 | 0 | 0 |
| train: field_tiles | 400 | 235 | 165 | 1088 |
| train: pasted | 1000 | 1000 | 0 | 9654 |
| train: web_cannabis | 901 | 204 | 697 | 6298 |
| **train total** | 6796 | 2741 | 4055 | 21883 |
| valid | 601 | 110 | 491 | 344 |
| test | 324 | 69 | 255 | 251 |

## Evaluation sets (leak policy keep-train)

Train keeps its photos. A valid/test photo is *leaked* when it is in a duplicate group (label_audit/dupes/groups.csv, or byte-identical) with a train image, or, for test, when the same photo is in valid. `data_v6.yaml` evaluates on `real/valid_clean.txt` and `real/test_clean.txt`; the rest is listed in `real/valid_leaked.txt` and `real/test_leaked.txt` and is not used for training either.

| set | photos | with sacs | empty | boxes |
|---|---:|---:|---:|---:|
| valid_clean | 380 | 42 | 338 | 143 |
| valid_leaked | 221 | 68 | 153 | 201 |
| test_clean | 191 | 20 | 171 | 108 |
| test_leaked | 133 | 49 | 84 | 143 |

Sources: real = corrected v5 photos; far = v5 far-away composites; neg_v5 = v5 look-alike negatives (linked into neg2/images under their old neg_ names); neg2 = negatives_web2; field / field_tiles / pasted = synthetic (field_tiles = 1280 px tiles of the field frames); web_cannabis = reviewed web photos (linked into real/web_cannabis).

## Box sizes per source (square root of box area, pixels of the stored image)

| source | 0-8 | 8-16 | 16-32 | 32-64 | 64-128 | 128-256 | 256+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| real | 2 | 26 | 296 | 589 | 520 | 294 | 18 |
| far | 210 | 972 | 951 | 762 | 200 | 3 | 0 |
| field_tiles | 2 | 580 | 475 | 31 | 0 | 0 | 0 |
| pasted | 4 | 415 | 2509 | 3794 | 2215 | 692 | 25 |
| web_cannabis | 0 | 232 | 2257 | 2720 | 889 | 195 | 5 |
| valid | 0 | 3 | 48 | 105 | 111 | 70 | 7 |
| test | 0 | 0 | 43 | 83 | 66 | 55 | 4 |

## Label changes

| what | from | split | count |
|---|---|---|---:|
| added | audit | test | 1 |
| added | audit | train | 7 |
| added | audit | valid | 3 |
| removed | audit | test | 3 |
| removed | audit | train | 1 |
| removed | degenerate | train | 1 |
| removed | photo review | train | 15 |
| removed | photo review | valid | 4 |
| replaced | audit | train | 2 |
| replaced | audit | valid | 1 |

Audit verdicts read: L:keep_label = 41, L:unclear = 12, L:use_prediction = 3, M:not_sac = 41, M:real_sac = 66, M:unclear = 55, S:not_sac = 7, S:real_sac = 159, S:unclear = 114.

`missing` candidates judged real_sac but not added: 55 note mentions a group/partial/duplicate box.

| id | file | line | what | why |
|---|---|---:|---|---|
| female:0 | train/IMG_1070_JPEG.rf.c680f2ad1a4af90d09b3f1e6384f2635.jpg | 0 | removed | photo review not_sac: flat pointed keeled bract/young calyx with hairy margin, sessile tight to stem, no stalk, not a smooth oval |
| female:0 | valid/IMG_1070_JPEG.rf.576ebe90358758961e91bc561616d259.jpg | 0 | removed | photo review not_sac: identical photo to train IMG_1070: flat pointed hairy-edged bract/calyx tight to stem (also train/valid duplicate) |
| female:0 | train/IMG_1075_JPEG.rf.c99c1856bb97d3f5bbafb1ffa6fce9a9.jpg | 0 | removed | photo review not_sac: same node as IMG_1070: pointed hairy-edged bract/calyx tight to stem under pistil cluster |
| female:1 | train/IMG_1083_JPEG.rf.1f27abe72e3ed0c3d6e04eaac25e2d53.jpg | 1 | removed | photo review not_sac: swollen calyx with pistils sprouting from its top |
| female:1 | train/IMG_1113_JPEG.rf.9857a33d27483555233e3aacd2f9953b.jpg | 1 | removed | photo review not_sac: crumpled fuzzy bract/young calyx cluster with white hairs, not a smooth oval |
| female:0 | train/IMG_1124_JPEG.rf.1cfd1d223a9f742b676cd3de8a97e0ea.jpg | 0 | removed | photo review not_sac: tiny leaf shoot: pointed serrated leaflets |
| female:0 | valid/help-are-these-pollen-sacs_jpeg.rf.5d9e88fab9495977416592c4b3991ec6.jpg | 0 | removed | photo review not_sac: small calyx with a white curled pistil coming out of its tip |
| growlight:12 | train/IMG_0773_jpeg.rf.021cc41f435bffe1369a4a82e3eaabb6.jpg | 12 | removed | photo review not_sac: box on dark gap/trichomes under leaf, no body in it |
| growlight:13 | train/IMG_0773_jpeg.rf.021cc41f435bffe1369a4a82e3eaabb6.jpg | 13 | removed | photo review not_sac: box on leaf blade at image edge, no body in it |
| growlight:0 | train/IMG_0779_jpeg.rf.485cafb7f521508299ff281a2f82fbe1.jpg | 0 | removed | photo review not_sac: smooth oval sitting inside a split trichome-covered bract with pistil: developing seed, not a sac |
| growlight:1 | train/IMG_0779_jpeg.rf.485cafb7f521508299ff281a2f82fbe1.jpg | 1 | removed | photo review not_sac: smooth oval sitting inside a split trichome-covered bract with pistil: developing seed, not a sac |
| growlight:2 | train/IMG_0779_jpeg.rf.485cafb7f521508299ff281a2f82fbe1.jpg | 2 | removed | photo review not_sac: smooth oval sitting inside a split trichome-covered bract with pistil: developing seed, not a sac |
| growlight:0 | train/IMG_0781_jpeg.rf.91b8090c6fe82c42c3935830223481f2.jpg | 0 | removed | photo review not_sac: smooth oval sitting inside a split trichome-covered bract with pistil: developing seed, not a sac |
| growlight:1 | train/IMG_0781_jpeg.rf.91b8090c6fe82c42c3935830223481f2.jpg | 1 | removed | photo review not_sac: smooth oval sitting inside a split trichome-covered bract with pistil: developing seed, not a sac |
| growlight:1 | train/IMG_0786_jpeg.rf.ae8c39d46b9e053135b0f745881caae2.jpg | 1 | removed | photo review not_sac: trichome-covered pointed calyx with a pistil hair from its tip |
| growlight:4 | train/IMG_0786_jpeg.rf.ae8c39d46b9e053135b0f745881caae2.jpg | 4 | removed | photo review not_sac: tiny box (~8 px) on blurred dark background, no body |
| growlight:0 | train/IMG_0791_jpeg.rf.95430d58f5c51eaf15b0efbcd9923113.jpg | 0 | removed | photo review not_sac: yellow oval inside hairy trichome-covered cup with pistils: seed in bract |
| growlight:1 | valid/IMG_0795_jpeg.rf.8ca9ac04cf15c279b20bf53617197aef.jpg | 1 | removed | photo review not_sac: smooth oval sitting inside a split trichome-covered bract with pistil: developing seed, not a sac |
| growlight:2 | valid/IMG_0795_jpeg.rf.8ca9ac04cf15c279b20bf53617197aef.jpg | 2 | removed | photo review not_sac: smooth oval sitting inside a split trichome-covered bract with pistil: developing seed, not a sac |
| S0011 | test/Screenshot-2024-08-06-171619_jpg.rf.c03cc8a4a55fadf53e53d03a2cacdfc8.jpg | 10 | removed | audit not_sac: pointed fuzzy leaf-like bract with midrib; no round body |
| S0015 | test/a6_jpg.rf.18fb855a50044449cdfd655ab5441125.jpg | 0 | removed | audit not_sac: pointed serrated leaf bud or stipule at node; no round body; blurred |
| S0101 | test/IMG_2044_jpeg.rf.fd8318d754a1ff83662c40ce6767663c.jpg | 0 | removed | audit not_sac: fuzzy pale shoot tip with narrow bracts and hair-like parts; no round body; only label in photo |
| S0174 | train/47_jpg.rf.3f1489b780443c832ee1ec9104e2ba23.jpg | 3 | removed | audit not_sac: small leaflet and drooping stipule |
| L0008 | valid/IMG_3538_jpeg.rf.b73d7905ba70b2d9e0e5aa26a870cfc8.jpg | 1 | replaced | box (349 621 597 794) -> prediction (418 683 517 806); label takes in bract leaves and stem around one hanging sac; prediction is tight on that sac |
| L0016 | train/IMG_3567_jpeg.rf.b68e4e1a0bb174778e7b29e5044a2136.jpg | 5 | replaced | box (579 825 649 903) -> prediction (569 774 686 910); label covers only the two lower hanging sacs; the upper sacs of the same cluster have no label; prediction covers the whole cluster |
| L0036 | train/IMG_3567_jpeg.rf.b1232b99c8a4f8dd1be1fd1635ca8938.jpg | 5 | replaced | box (527 390 635 500) -> prediction (544 374 621 455); label is mostly leaf; prediction is tighter round the three sacs in the leaf gap |
| degenerate | train/a3_jpg.rf.cb9915d47070721aee3e165b4c1566cb.jpg | 6 | removed | degenerate box 2.6 x 0.4 px |
| M0005 | train/Cannabis-sativa-Pine-walk-P1055458_jpg.rf.771d82e56554e8a2732085a4758f0100.jpg | 27 | added | audit real_sac, box (877 512 940 614); hanging sac starting to open below an open flower; clear |
| M0013 | train/DSCF0142_WP_jpg.rf.9a671fecd7b6e4a79ce44b123ec388d6.jpg | 19 | added | audit real_sac, box (347 321 441 412); small purple hairy sac partly hidden behind labelled ones |
| M0036 | train/Screenshot-2024-08-20-234619_jpg.rf.528cccfe982e14d471e095bf8d304fb7.jpg | 9 | added | audit real_sac, box (588 522 666 630); ridged sac starting to open next to labelled sacs; partly hidden; plant also shows female calyxes (hermaphrodite) |
| M0037 | valid/IMG_3628_jpeg.rf.0533ed99fc2777dbf52be43bc5c4f63f.jpg | 3 | added | audit real_sac, box (94 892 133 921); tiny; blurred; stalked oval bud beside stem |
| M0055 | valid/IMG_3600_jpeg.rf.c43f9e8013f77de603c0707081c4ac3e.jpg | 5 | added | audit real_sac, box (135 404 200 500); ridged sac next to fingernail |
| M0062 | train/IMG_3537_jpeg.rf.1d5d084a5aab9afbabccd38622cb1b27.jpg | 2 | added | audit real_sac, box (216 1155 314 1259); single bud on short stalk at node; blurred |
| M0075 | test/IMG_1280_PNG.rf.3305d1ee4915678c7ccf6a3d3c4cb96b.jpg | 28 | added | audit real_sac, box (145 842 183 890); blurred; between labelled sacs |
| M0081 | train/IMG_1281_PNG.rf.aa1c05415f8b24e8dc97d2b4a9f4bf14.jpg | 19 | added | audit real_sac, box (87 34 127 82); ridged sac next to labelled ones |
| M0089 | train/Screenshot-2024-08-20-234336_jpg.rf.f7d4b5a70e99a566d04a1bd8068ccd1e.jpg | 11 | added | audit real_sac, box (832 52 920 175); pale unlabelled sac among labelled ones; partly under caption text |
| M0115 | train/IMG_2018_jpeg.rf.1e4810970d5fd1d41f81f7d7947ab757.jpg | 3 | added | audit real_sac, box (669 1178 741 1232); clear single sac |
| M0145 | valid/20220810_070938711_iOS_jpg.rf.382a047e5bd619856abf38cd9727345c.jpg | 2 | added | audit real_sac, box (60 525 96 552); single pale ridged oval on short stalk at node beside stipule; early preflower |

## Excluded photos

| photo | why |
|---|---|
| valid/IMG_0787_jpeg.rf.9371560b1058c47c7fc8a1636b92364a.jpg | NOT excluded (kept in valid), but growlight review says not usable (plant: unclear) |
| valid/IMG_0795_jpeg.rf.8ca9ac04cf15c279b20bf53617197aef.jpg | NOT excluded (kept in valid), but growlight review says not usable (plant: female) |
| train/IMG_0779_jpeg.rf.485cafb7f521508299ff281a2f82fbe1.jpg | growlight review: not usable (plant: female) |
| train/IMG_0780_jpeg.rf.26537acc6c645e80c8c0a5b74b0aeaaa.jpg | growlight review: not usable (plant: unclear) |
| train/IMG_0781_jpeg.rf.91b8090c6fe82c42c3935830223481f2.jpg | growlight review: not usable (plant: female) |
| train/IMG_0791_jpeg.rf.95430d58f5c51eaf15b0efbcd9923113.jpg | growlight review: not usable (plant: female) |
| train/IMG_0792_jpeg.rf.d43c0c59d8a6be8a058d049ef23b1106.jpg | growlight review: not usable (plant: unclear) |
| train/IMG_0793_jpeg.rf.e9422740327085dd679ce5c0effb7af4.jpg | growlight review: not usable (plant: unclear) |
| train/IMG_0803_jpeg.rf.fc3a3986197dfcd11a28d09cceec339d.jpg | growlight review: not usable (plant: unclear) |
| train/IMG_0805_jpeg.rf.6b8d433a0cd71c90500085b59bb367ff.jpg | growlight review: not usable (plant: unclear) |
| train/far0_47_jpg.rf.3f1489b780443c832ee1ec9104e2ba23.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_Cannabis-sativa-Pine-walk-P1055458_jpg.rf.771d82e56554e8a2732085a4758f0100.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_DSCF0142_WP_jpg.rf.9a671fecd7b6e4a79ce44b123ec388d6.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_0773_jpeg.rf.021cc41f435bffe1369a4a82e3eaabb6.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_0779_jpeg.rf.485cafb7f521508299ff281a2f82fbe1.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_0780_jpeg.rf.26537acc6c645e80c8c0a5b74b0aeaaa.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_0781_jpeg.rf.91b8090c6fe82c42c3935830223481f2.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_0786_jpeg.rf.ae8c39d46b9e053135b0f745881caae2.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_0791_jpeg.rf.95430d58f5c51eaf15b0efbcd9923113.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_0792_jpeg.rf.d43c0c59d8a6be8a058d049ef23b1106.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_0793_jpeg.rf.e9422740327085dd679ce5c0effb7af4.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_0803_jpeg.rf.fc3a3986197dfcd11a28d09cceec339d.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_0805_jpeg.rf.6b8d433a0cd71c90500085b59bb367ff.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_1070_JPEG.rf.c680f2ad1a4af90d09b3f1e6384f2635.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_1075_JPEG.rf.c99c1856bb97d3f5bbafb1ffa6fce9a9.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_1083_JPEG.rf.1f27abe72e3ed0c3d6e04eaac25e2d53.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_1113_JPEG.rf.9857a33d27483555233e3aacd2f9953b.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_1124_JPEG.rf.1cfd1d223a9f742b676cd3de8a97e0ea.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_1281_PNG.rf.aa1c05415f8b24e8dc97d2b4a9f4bf14.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_2018_jpeg.rf.1e4810970d5fd1d41f81f7d7947ab757.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_3537_jpeg.rf.1d5d084a5aab9afbabccd38622cb1b27.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_3567_jpeg.rf.b1232b99c8a4f8dd1be1fd1635ca8938.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_IMG_3567_jpeg.rf.b68e4e1a0bb174778e7b29e5044a2136.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_Screenshot-2024-08-20-234336_jpg.rf.f7d4b5a70e99a566d04a1bd8068ccd1e.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_Screenshot-2024-08-20-234619_jpg.rf.528cccfe982e14d471e095bf8d304fb7.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far0_a3_jpg.rf.cb9915d47070721aee3e165b4c1566cb.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_47_jpg.rf.3f1489b780443c832ee1ec9104e2ba23.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_Cannabis-sativa-Pine-walk-P1055458_jpg.rf.771d82e56554e8a2732085a4758f0100.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_DSCF0142_WP_jpg.rf.9a671fecd7b6e4a79ce44b123ec388d6.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_0773_jpeg.rf.021cc41f435bffe1369a4a82e3eaabb6.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_0779_jpeg.rf.485cafb7f521508299ff281a2f82fbe1.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_0780_jpeg.rf.26537acc6c645e80c8c0a5b74b0aeaaa.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_0781_jpeg.rf.91b8090c6fe82c42c3935830223481f2.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_0786_jpeg.rf.ae8c39d46b9e053135b0f745881caae2.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_0791_jpeg.rf.95430d58f5c51eaf15b0efbcd9923113.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_0792_jpeg.rf.d43c0c59d8a6be8a058d049ef23b1106.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_0793_jpeg.rf.e9422740327085dd679ce5c0effb7af4.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_0803_jpeg.rf.fc3a3986197dfcd11a28d09cceec339d.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_0805_jpeg.rf.6b8d433a0cd71c90500085b59bb367ff.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_1070_JPEG.rf.c680f2ad1a4af90d09b3f1e6384f2635.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_1075_JPEG.rf.c99c1856bb97d3f5bbafb1ffa6fce9a9.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_1083_JPEG.rf.1f27abe72e3ed0c3d6e04eaac25e2d53.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_1113_JPEG.rf.9857a33d27483555233e3aacd2f9953b.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_1124_JPEG.rf.1cfd1d223a9f742b676cd3de8a97e0ea.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_1281_PNG.rf.aa1c05415f8b24e8dc97d2b4a9f4bf14.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_2018_jpeg.rf.1e4810970d5fd1d41f81f7d7947ab757.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_3537_jpeg.rf.1d5d084a5aab9afbabccd38622cb1b27.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_3567_jpeg.rf.b1232b99c8a4f8dd1be1fd1635ca8938.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_IMG_3567_jpeg.rf.b68e4e1a0bb174778e7b29e5044a2136.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_Screenshot-2024-08-20-234336_jpg.rf.f7d4b5a70e99a566d04a1bd8068ccd1e.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_Screenshot-2024-08-20-234619_jpg.rf.528cccfe982e14d471e095bf8d304fb7.jpg | far-away composite of a photo whose labels changed or that was excluded |
| train/far1_a3_jpg.rf.cb9915d47070721aee3e165b4c1566cb.jpg | far-away composite of a photo whose labels changed or that was excluded |

## Warnings

- S0087: crop verdict not_sac but the photo review says line 1 of train/IMG_0784_jpeg.rf.70dcd74d6b431e06bc0925c895aa16c6.jpg is real_sac; label kept

## Sanity checks passed

- all 6796 training images exist and open; all labels parse with values in [0, 1]
- no training image is byte-identical to any of 1796 protected files (valid_clean/test_clean, held-out negatives, web_test_images)
- no photo in valid_clean/test_clean shares a duplicate group with a training image, or with the other clean set
- no training image carries a held-out or web test file name
