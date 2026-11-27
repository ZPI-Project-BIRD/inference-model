# inference-model

## Dependencies

All in `requirements.txt`

## Run the inference database worker

The worker requires:

- PostgreSQL on `localhost:5432` with the Geoportal migrations applied;
- Floci on `http://localhost.floci.io:4566`;
- downloaded feature TIFFs and pending recognition jobs in the database.

From this repository's root, create the environment and download the trained B3
checkpoint:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/hf download McAntek/building-segmentation-poland-b3 \
  --revision c950b74ced2867457054decc4264b4588329cb31 \
  --local-dir .cache/models/building-segmentation-poland-b3
```

Create the local configuration and start the worker:

```bash
cp .env.example .env
.venv/bin/python -u -m geo_inference.database_worker
```

The checked-in example is ready for the local stack. In particular, these
values connect the worker to Floci's feature storage:

```dotenv
MINIO_ENDPOINT=localhost.floci.io:4566
MINIO_ACCESS_KEY=test
MINIO_SECRET_KEY=test
MINIO_SOURCE_BUCKET=features
MINIO_SECURE=false
```

`MINIO_ENDPOINT` is a `host:port` value without an `http://` prefix. The
downloader writes each `<feature-id>.tif` object to its `S3_SOURCE_BUCKET`,
which is `features` in the local Floci configuration, and stores that object
key in `geoportal.features.object_name`. The inference worker therefore must
use `MINIO_SOURCE_BUCKET=features` as well; `tiles` is a different bucket.

The worker validates the bucket and database schema at startup, loads the model
from `MODEL_DIR`, and then immediately begins claiming pending jobs. Results are
stored in PostgreSQL and under `RESULTS_DIR`. Stop it with `Ctrl+C`.

See [`geo_inference/README.md`](geo_inference/README.md) for the configuration
and processing details.

## About

Training pipliene for the inference model for detecting buildings.

1. Download and build the dataset using scripts in dataset building. The script dowloads data from geoportal. First it dowloads the building data.
2. Create train, validation, and test crop manifests using the script in dataset cropping.
3. Run the training script using the crop manifests created in the previous step.

## Trained models

The following models were trained using this pipeline:

- [Building Segmentation Poland — B2](https://huggingface.co/McAntek/building-segmentation-poland-b2)
- [Building Segmentation Poland — B3](https://huggingface.co/McAntek/building-segmentation-poland-b3)
- **[Building Segmentation Poland — B5](https://huggingface.co/McAntek/building-segmentation-poland-b5)**



First I tested different avaible models I could find on Hugging Face. They did perform well, when it came to areas with a lot of buildings, but struggled when it came to country side areas with low amounts of buildings. 

Thus I decided to train our own model. While testing the models, I used data from geoportal. After a bit of reaserch I discovered that you can use the data from geoportal for model training.

Next up was finding a way to download the data, and geoportal actually has a feature for that - wcs. It dowloads high resulution orthophotomaps. I used this, along with the building map to crete a dataset of masks, that I can later on train the detection ai on. That is what the script in `dataset_building` is for.

The model I decided to use is the **Nvidia Segformer b3**. B3, bc its the biggest one that will train on a rtx 4060 in a resonable time. I'm still experimaenting with b5, but will see how that works out. The model takes in 512x512 images, so I needed to prepare the dataset further. I decided that instead of cutting each image and saving the cut parts, the better approach would be saving the cuts in a file. Cutting an image to a desired size is not computationally heavy, but saving each cut does take up a lot of storage space. So that is what `dataset cropping does`.

Once the crop manifests are ready, the training script reads each row and loads the corresponding image and mask crop directly from the original files. This means the dataset stores crop locations instead of creating a separate image file for every sample. The script starts with a SegFormer encoder pretrained on general image data, then adds a segmentation head that predicts whether each pixel belongs to a building. During training, it applies random flips and rotations to both the image and mask, as well as small changes to image brightness and color, to help the model handle variation in aerial imagery.

The model is trained using a combination of binary cross-entropy and Dice loss, which compares its pixel predictions with the building masks. After each training epoch, the script evaluates the model on the validation crops and records IoU, Dice, precision, and recall. It saves the checkpoint with the best validation IoU as the final model, while also keeping the latest checkpoint so training can be resumed. If a test manifest is available, the best model is evaluated on it after training; this gives a final performance check on data that was not used to update the model weights.

Right now the poligonazartion has two modes, will see what to do with them, one rectangular, one just aligning the sides of the polygon. 

Also more models in training, will udate readme when the training finishes.

## Project atlas

A project area usually overlaps several orthophoto sheets from Geoportal. These sheets don't always match: neighbouring ones can have different resolutions (for example 5 cm next to 25 cm) and sometimes different coordinate systems. They also cut straight through buildings at their edges.

Running the model on each sheet separately caused problems. A building on the border between two sheets was cut in half or detected twice, and sheets with a different resolution gave worse results because the model saw them at the wrong scale.

So before detection, the worker stitches all of the project's sheets into one image, the **atlas**:

1. It picks one coordinate system for the whole project: the UTM zone around the project's centre, so distances and areas are in metres.
2. It uses the finest resolution among the sheets, so no detail is lost.
3. It reprojects every sheet onto that common grid. Where sheets overlap, the sharper one wins.
4. It writes the result block by block into a single GeoTIFF (`project_atlas.tif`), so large projects don't have to fit in memory. Places with no imagery are left empty (0).

The model then runs once over the whole atlas, limited to the project area. It works in overlapping 512 px tiles, so nothing is cut at a tile edge. Each tile is resampled to the resolution the model was trained on, whatever resolution the source imagery has. Buildings are sent to the database as they're found, and all results are converted back to the coordinate system of the project's source imagery before they're saved.

## Land cover (forest, water, roads)

Apart from buildings, the worker can also detect forest, water and roads. This uses a second model that runs on the same atlas right after the building model.

**Dataset.** I reused the datasets that I already downloaded. The BDOT10k packages saved for the building masks contain every map layer, including forest (`OT_PTLZ_A`), lakes and wide rivers (`OT_PTWP_A`), rivers and canals (`OT_SWRS_L`, `OT_SWKN_L`) and road carriageways (`OT_SKJZ_L`). Rivers and roads are lines in BDOT, so `dataset_building/build_landcover_masks.py` widens them using their recorded width. Where no width is recorded, it uses a typical width for the road class. Each mask pixel is background, forest, water, road, or "no imagery", which training ignores.

**Scale.** Forests and lakes need much more context than buildings. At 10 cm per pixel, a 512 px crop covers only 51 m, often entirely inside one forest. So the land-cover model works at 0.5 m per pixel, where a crop covers about 256 m. Each tile is only about 205 m wide at that scale, so `dataset_cropping/crop_landcover_dataset.py` first stitches each dataset into one 0.5 m image and then picks crops from it. Water is rare (1–3% of pixels), so crops are chosen to include enough of it. Train, validation and test crops come from separate 1 km blocks, as with buildings.

**Model.** `train_model/train_landcover.py` trains a SegFormer B3 with four outputs (background, forest, water, road). I didn't use B5: it barely helped for buildings, and here the limit is the noisy BDOT labels, not model size. Results on the test set:

| Forest | Water | Road | Mean |
|---|---|---|---|
| 0.71 IoU | 0.83 IoU | 0.57 IoU | 0.70 IoU |

Roads score lowest, mostly because of the labels. BDOT includes forest tracks hidden under tree cover, and it doesn't count sidewalks or parking lots as road.

**Polygonization.** The two building methods force right angles, which doesn't suit natural shapes, so land cover has its own module, `geo_inference/geometry_landcover.py`:

- Forest and water edges are smoothed before the polygons are traced. All classes are traced from one map, so a forest and the lake next to it share the same border, with no gaps or overlaps.
- Roads become centrelines. The road mask is thinned to a one-pixel line and turned into a network. Short stubs are removed, small gaps (trees, shadows) are joined, the lines are smoothed, and each line gets an estimated width.
- Roads are cut out of the forest polygons, so forest isn't drawn over a road.