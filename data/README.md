# Dataset

The dataset contains 20 files in each of the six required categories. Original files are retained under `data/images/`.
Three manuscript images have adjacent `_gt.png` rough binary ink masks.

Third-party dataset files and result figures derived from them are excluded from the public Git history until their redistribution terms are confirmed. The collector can recreate these local files; review each source's terms before publishing them.

| File name | Type | Source | Licence | Bit depth | Size | Why it is in the dataset |
|---|---|---|---|---|---|---|
| dicom_01_CT_small.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 16 | 128x128 pixels | DICOM ingestion and windowing experiments |
| dicom_02_MR_small.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 16 | 64x64 pixels | DICOM ingestion and windowing experiments |
| dicom_03_693_J2KI.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 14 | 512x512 pixels | DICOM ingestion and windowing experiments |
| dicom_04_SC_rgb_dcmtk_+eb+cy+s4.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 8 | 100x100 pixels | DICOM ingestion and windowing experiments |
| dicom_05_rtdose_rle.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 32 | 10x15 pixels | DICOM ingestion and windowing experiments |
| dicom_06_examples_jpeg2k.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 8 | 640x480 pixels | DICOM ingestion and windowing experiments |
| dicom_07_SC_rgb_small_odd_big_endian.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 8 | 3x3 pixels | DICOM ingestion and windowing experiments |
| dicom_08_MR_small_implicit.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 16 | 64x64 pixels | DICOM ingestion and windowing experiments |
| dicom_09_SC_rgb_dcmtk_+eb+cy+n1.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 8 | 100x100 pixels | DICOM ingestion and windowing experiments |
| dicom_10_SC_rgb_rle_16bit.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 16 | 100x100 pixels | DICOM ingestion and windowing experiments |
| dicom_11_rtdose.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 32 | 10x15 pixels | DICOM ingestion and windowing experiments |
| dicom_12_rtdose_expb_1frame.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 32 | 10x10 pixels | DICOM ingestion and windowing experiments |
| dicom_13_examples_overlay.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 12 | 484x300 pixels | DICOM ingestion and windowing experiments |
| dicom_14_MR_small_jp2klossless.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 16 | 64x64 pixels | DICOM ingestion and windowing experiments |
| dicom_15_SC_rgb_gdcm_KY.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 8 | 100x100 pixels | DICOM ingestion and windowing experiments |
| dicom_16_SC_rgb_dcmtk_+eb+cy+np.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 8 | 100x100 pixels | DICOM ingestion and windowing experiments |
| dicom_17_ExplVR_BigEnd.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 8 | 80x60 pixels | DICOM ingestion and windowing experiments |
| dicom_18_examples_ybr_color.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 8 | 240x30 pixels | DICOM ingestion and windowing experiments |
| dicom_19_JPEG2000.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 16 | 256x1024 pixels | DICOM ingestion and windowing experiments |
| dicom_20_rtdose_rle_1frame.dcm | dicom | pydicom bundled test data | pydicom test data; educational use only, not clinical use | 32 | 10x10 pixels | DICOM ingestion and windowing experiments |
| manuscript_01_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 2467x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_01_iam_line_gt.png | manuscript | Rough automatic Otsu threshold of the adjacent manuscript image | CC0 / derived for this project | 8 | 2467x128 pixels | Binary manuscript ink ground truth |
| manuscript_02_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 2667x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_02_iam_line_gt.png | manuscript | Rough automatic Otsu threshold of the adjacent manuscript image | CC0 / derived for this project | 8 | 2667x128 pixels | Binary manuscript ink ground truth |
| manuscript_03_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 2235x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_03_iam_line_gt.png | manuscript | Rough automatic Otsu threshold of the adjacent manuscript image | CC0 / derived for this project | 8 | 2235x128 pixels | Binary manuscript ink ground truth |
| manuscript_04_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 3396x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_05_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 2984x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_06_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 2399x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_07_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 2363x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_08_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 888x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_09_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 1341x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_10_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 1486x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_11_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 1371x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_12_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 1308x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_13_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 1415x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_14_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 2007x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_15_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 1653x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_16_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 1664x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_17_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 2006x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_18_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 1888x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_19_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 1802x128 pixels | Handwritten manuscript page for mask and seam experiments |
| manuscript_20_iam_line.png | manuscript | Hugging Face Teklia/IAM-line | IAM dataset research-use terms | 8 | 1892x128 pixels | Handwritten manuscript page for mask and seam experiments |
| natural_01_camera.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 512x512 pixels | Natural image for bit-plane and requantization experiments |
| natural_02_coins.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 384x303 pixels | Natural image for bit-plane and requantization experiments |
| natural_03_moon.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 512x512 pixels | Natural image for bit-plane and requantization experiments |
| natural_04_astronaut.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 512x512 pixels | Natural image for bit-plane and requantization experiments |
| natural_05_cat.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 451x300 pixels | Natural image for bit-plane and requantization experiments |
| natural_06_chelsea.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 451x300 pixels | Natural image for bit-plane and requantization experiments |
| natural_07_clock.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 400x300 pixels | Natural image for bit-plane and requantization experiments |
| natural_08_coffee.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 600x400 pixels | Natural image for bit-plane and requantization experiments |
| natural_09_colorwheel.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 371x370 pixels | Natural image for bit-plane and requantization experiments |
| natural_10_grass.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 512x512 pixels | Natural image for bit-plane and requantization experiments |
| natural_11_gravel.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 512x512 pixels | Natural image for bit-plane and requantization experiments |
| natural_12_horse.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 400x328 pixels | Natural image for bit-plane and requantization experiments |
| natural_13_hubble.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 1000x872 pixels | Natural image for bit-plane and requantization experiments |
| natural_14_immunohistochemistry.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 512x512 pixels | Natural image for bit-plane and requantization experiments |
| natural_15_page.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 384x191 pixels | Natural image for bit-plane and requantization experiments |
| natural_16_retina.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 1411x1411 pixels | Natural image for bit-plane and requantization experiments |
| natural_17_rocket.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 640x427 pixels | Natural image for bit-plane and requantization experiments |
| natural_18_skin.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 1280x960 pixels | Natural image for bit-plane and requantization experiments |
| natural_19_text.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 448x172 pixels | Natural image for bit-plane and requantization experiments |
| natural_20_brick.png | natural | skimage.data bundled/public sample | BSD-licensed scikit-image data | 8 | 512x512 pixels | Natural image for bit-plane and requantization experiments |
| satellite_01_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_02_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_03_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_04_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_05_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_06_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_07_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_08_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_09_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_10_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_11_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_12_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_13_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_14_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_15_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_16_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_17_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_18_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_19_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| satellite_20_eurosat.png | satellite | Hugging Face blanchon/EuroSAT_RGB | EuroSAT dataset terms (verify before publication) | 8 | 64x64 pixels | Satellite tile for texture, windowing, and seam experiments |
| telemetry_01_0_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_02_1_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_03_2_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_04_3_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_05_0_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_06_1_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_07_2_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_08_3_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_09_0_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_10_1_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_11_2_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_12_3_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_13_0_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_14_1_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_15_2_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_16_3_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_17_0_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_18_1_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_19_2_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| telemetry_20_3_16bit.tif | telemetry | Generated locally as a 16-bit synthetic sensor image | CC0 | 16 | 1200x900 pixels | Test 16-bit range preservation and windowing |
| text_01_text.png | text | skimage.data | BSD-licensed scikit-image data | 8 | 448x172 pixels | Text/page sample for bit-plane and mask experiments |
| text_02_page.png | text | skimage.data | BSD-licensed scikit-image data | 8 | 384x191 pixels | Text/page sample for bit-plane and mask experiments |
| text_03_camera.png | text | skimage.data | BSD-licensed scikit-image data | 8 | 512x512 pixels | Text/page sample for bit-plane and mask experiments |
| text_04_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 762x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_05_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 762x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_06_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 762x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_07_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 762x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_08_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 771x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_09_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 762x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_10_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 754x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_11_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 762x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_12_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 762x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_13_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 762x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_14_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 762x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_15_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 762x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_16_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 762x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_17_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 762x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_18_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 754x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_19_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 762x1000 pixels | Scanned printed form for text-mask and seam experiments |
| text_20_funsd_form.png | text | Hugging Face nielsr/funsd | FUNSD dataset terms (verify before publication) | 8 | 777x1000 pixels | Scanned printed form for text-mask and seam experiments |
