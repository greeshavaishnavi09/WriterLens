import os
import errno
import hashlib
import sqlite3
import tempfile
import time
from contextlib import closing

import PIL
import json
import re

import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from Handwriting_Verification_Using_Siamese_Neural_Networks.entity.config_entity import DataTransformationConfig

from Handwriting_Verification_Using_Siamese_Neural_Networks.logging import logger

# Components

class DataTransformation:

    def __init__(self, config: DataTransformationConfig):

        self.config = config

        self.excluded_images = []
        self.processing_errors = []

        self.split_names = [
            "train",
            "validation",
            "test"
        ]


    # 1. Load dataset artifacts

    def load_data(self):

        logger.info("Loading Data Transformation input artifacts.")

        image_df = pd.read_csv(
            self.config.image_inspection_file
        )

        resolved_df = pd.read_csv(
            self.config.resolved_reference_file
        )

        writer_df = pd.read_csv(
            self.config.writer_statistics_file
        )

        quality_df = pd.read_csv(
            self.config.quality_sample_file
        )

        with open(
            self.config.eda_report_file,
            "r",
            encoding="utf-8"
        ) as file:

            eda_report = json.load(file)

        logger.info(
            f"Loaded {len(image_df)} image records."
        )

        return (
            image_df,
            resolved_df,
            writer_df,
            quality_df,
            eda_report
        )


    # 2. Prepare image metadata

    def prepare_data(self, image_df, resolved_df):

        category = self.config.dataset[
            "primary_category"
        ]

        df = image_df[
            image_df["Category"] == category
        ].copy()

        # Preserve original dataset split

        df["Original_Split"] = df["Split"]

        # Extract writer ID from image filename

        df["Writer_ID"] = pd.to_numeric(
            df["Image_Name"].str.extract(
                r"^(\d+)-",
                expand=False
            ),
            errors="coerce"
        ).astype("Int64")

        # Extract parent page identifier

        df["Parent_Page_ID"] = (
            df["Image_Name"]
            .str.extract(
                r"^(\d+-\d+)",
                expand=False
            )
        )

        # Prepare validated parent-page metadata

        parent_df = resolved_df[
            [
                "Split",
                "Writer_ID",
                "Resolved_Image_Name"
            ]
        ].copy()

        parent_df["Parent_Page_ID"] = (
            parent_df["Resolved_Image_Name"]
            .str.extract(
                r"^(\d+-\d+)",
                expand=False
            )
        )

        parent_df = parent_df.rename(
            columns={
                "Writer_ID": "Parent_Writer_ID"
            }
        )

        parent_df = parent_df[
            [
                "Split",
                "Parent_Page_ID",
                "Parent_Writer_ID"
            ]
        ]

        # Merge image metadata with validated parent pages

        df = df.merge(
            parent_df,
            on=[
                "Split",
                "Parent_Page_ID"
            ],
            how="left",
            validate="many_to_one"
        )

        df["Writer_Match"] = (
            df["Writer_ID"]
            == df["Parent_Writer_ID"]
        ).fillna(False)

        logger.info(
            f"Selected category: {category}"
        )

        logger.info(
            f"Selected image records: {len(df)}"
        )

        return df


    # 3. Filter invalid image records

    def filter_data(self, df, quality_df):

        df = df.copy()

        valid_mask = pd.Series(
            True,
            index=df.index
        )

        checks = {
            "Missing writer ID":
                df["Writer_ID"].isna(),

            "Invalid image dimensions":
                (
                    (df["Width"] <= 0)
                    | (df["Height"] <= 0)
                )
        }

        if self.config.quality["skip_invalid_images"]:

            checks["Invalid image"] = (
                ~df["Is_Valid"]
                .astype(str)
                .str.lower()
                .isin(["true", "1"])
            )

        if self.config.quality["verify_parent_page"]:

            checks["Missing parent page"] = (
                df["Parent_Writer_ID"].isna()
            )

        if self.config.quality["verify_writer_identity"]:

            checks["Writer identity mismatch"] = (
                ~df["Writer_Match"]
            )

        if self.config.quality[
            "exclude_review_flagged_images"
        ]:

            flagged_paths = set(
                quality_df.loc[
                    quality_df["Review_Flag"]
                    .astype(str)
                    .str.lower()
                    .isin(["true", "1"]),
                    "Image_Path"
                ]
            )

            checks["Quality review flag"] = (
                df["Image_Path"].isin(flagged_paths)
            )

        for reason, invalid_mask in checks.items():

            invalid_mask = invalid_mask.fillna(True)

            rejected_df = df[
                valid_mask & invalid_mask
            ]

            for row in rejected_df.itertuples():

                self.excluded_images.append({
                    "Split": row.Split,
                    "Image_Name": row.Image_Name,
                    "Image_Path": row.Image_Path,
                    "Reason": reason
                })

            valid_mask = (
                valid_mask & ~invalid_mask
            )

        df = df[valid_mask].copy()

        df["Writer_ID"] = (
            df["Writer_ID"].astype(int)
        )

        if df["Image_Path"].duplicated().any():

            raise ValueError(
                "Duplicate image paths detected."
            )

        logger.info(
            f"Eligible images: {len(df)}"
        )

        logger.info(
            f"Excluded images: {len(self.excluded_images)}"
        )

        return df


    # 4. Writer-independent dataset splitting

    def split_data(self, df):

        if not self.config.dataset[
            "preserve_original_test_split"
        ]:

            raise ValueError(
                "The original CVL test split must be preserved."
            )

        if not self.config.dataset[
            "writer_independent_split"
        ]:

            raise ValueError(
                "Writer-independent splitting is required."
            )

        train_df = df[
            df["Original_Split"] == "train"
        ].copy()

        test_df = df[
            df["Original_Split"] == "test"
        ].copy()

        original_train_writers = sorted(
            train_df["Writer_ID"].unique()
        )

        original_test_writers = set(
            test_df["Writer_ID"].unique()
        )

        if (
            set(original_train_writers)
            & original_test_writers
        ):

            raise ValueError(
                "Original train-test writer leakage detected."
            )

        train_writers, validation_writers = (
            train_test_split(
                original_train_writers,

                test_size=self.config.dataset[
                    "validation_ratio"
                ],

                random_state=self.config.random_seed,

                shuffle=True
            )
        )

        validation_df = train_df[
            train_df["Writer_ID"].isin(
                validation_writers
            )
        ].copy()

        train_df = train_df[
            train_df["Writer_ID"].isin(
                train_writers
            )
        ].copy()

        train_df["Split"] = "train"

        validation_df["Split"] = "validation"

        test_df["Split"] = "test"

        datasets = {
            "train": train_df,
            "validation": validation_df,
            "test": test_df
        }

        for split, split_df in datasets.items():

            logger.info(
                f"{split}: "
                f"{len(split_df)} images, "
                f"{split_df['Writer_ID'].nunique()} writers"
            )

        return datasets


    # 5. Validate dataset splits

    def validate_splits(self, datasets):

        train_writers = set(
            datasets["train"]["Writer_ID"]
        )

        validation_writers = set(
            datasets["validation"]["Writer_ID"]
        )

        test_writers = set(
            datasets["test"]["Writer_ID"]
        )

        train_validation_overlap = (
            train_writers & validation_writers
        )

        train_test_overlap = (
            train_writers & test_writers
        )

        validation_test_overlap = (
            validation_writers & test_writers
        )

        if (
            train_validation_overlap
            or train_test_overlap
            or validation_test_overlap
        ):

            raise ValueError(
                "Writer leakage detected between dataset splits."
            )

        for split, split_df in datasets.items():

            if split_df.empty:

                raise ValueError(
                    f"{split} dataset is empty."
                )

        combined_df = pd.concat(
            datasets.values(),
            ignore_index=True
        )

        # Raw metadata and processed metadata use different column names.
        path_column = (
            "Original_Image_Path"
            if "Original_Image_Path" in combined_df.columns
            else "Image_Path"
        )

        if combined_df[path_column].isna().any() or combined_df[path_column].duplicated().any():

            raise ValueError(
                "Duplicate image paths across splits."
            )

        if (
            "Processed_Image_Path" in combined_df.columns
            and combined_df["Processed_Image_Path"].duplicated().any()
        ):
            raise ValueError("Duplicate processed image paths across splits.")

        logger.info(
            "Writer-independent split validation passed."
        )


    # 6. Read image

    def read_image(self, image_path):

        with Image.open(image_path) as image:

            image = image.convert("RGB")

            image = np.array(image)

        return image


    # 7. Grayscale conversion

    def convert_to_grayscale(self, image):

        if image.ndim == 3:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2GRAY
            )

        return image


    # 8. Noise reduction

    def reduce_noise(self, image):

        params = self.config.noise_reduction

        if not params["enabled"]:

            return image

        kernel_size = int(
            params["kernel_size"]
        )

        if kernel_size < 3 or kernel_size % 2 == 0:

            raise ValueError(
                "Noise reduction kernel must be odd and >= 3."
            )

        method = params["method"]

        if method == "gaussian":

            image = cv2.GaussianBlur(
                image,
                (kernel_size, kernel_size),
                0
            )

        elif method == "median":

            image = cv2.medianBlur(
                image,
                kernel_size
            )

        else:

            raise ValueError(
                f"Unsupported noise reduction: {method}"
            )

        return image


    # 9. Contrast enhancement

    def enhance_contrast(self, image):

        params = self.config.contrast_enhancement

        if not params["enabled"]:

            return image

        method = params["method"]

        if method == "clahe":

            clahe = cv2.createCLAHE(

                clipLimit=float(
                    params["clip_limit"]
                ),

                tileGridSize=tuple(
                    params["tile_grid_size"]
                )
            )

            image = clahe.apply(image)

        elif method == "histogram_equalization":

            image = cv2.equalizeHist(image)

        else:

            raise ValueError(
                f"Unsupported contrast method: {method}"
            )

        return image


    # 10. Image thresholding

    def apply_thresholding(self, image):

        params = self.config.thresholding

        if not params["enabled"]:

            return image

        method = params["method"]

        max_value = int(
            params["max_value"]
        )

        if method == "otsu":

            _, image = cv2.threshold(
                image,
                0,
                max_value,
                cv2.THRESH_BINARY
                + cv2.THRESH_OTSU
            )

        elif method == "global":

            _, image = cv2.threshold(
                image,
                int(params["threshold_value"]),
                max_value,
                cv2.THRESH_BINARY
            )

        elif method == "adaptive":

            image = cv2.adaptiveThreshold(
                image,
                max_value,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                int(params["adaptive_block_size"]),
                int(params["adaptive_c"])
            )

        else:

            raise ValueError(
                f"Unsupported thresholding: {method}"
            )

        return image


    # 11. Morphological operations

    def apply_morphology(self, image):

        params = self.config.morphology

        if not params["enabled"]:

            return image

        kernel_size = int(
            params["kernel_size"]
        )

        kernel = np.ones(
            (kernel_size, kernel_size),
            dtype=np.uint8
        )

        iterations = int(
            params["iterations"]
        )

        # Invert so handwriting becomes foreground

        foreground = 255 - image

        operations = {
            "opening": cv2.MORPH_OPEN,
            "closing": cv2.MORPH_CLOSE,
            "erosion": cv2.MORPH_ERODE,
            "dilation": cv2.MORPH_DILATE
        }

        operation = params["operation"]

        if operation not in operations:

            raise ValueError(
                f"Unsupported morphology: {operation}"
            )

        foreground = cv2.morphologyEx(
            foreground,
            operations[operation],
            kernel,
            iterations=iterations
        )

        image = 255 - foreground

        return image


    # 12. Foreground cropping

    def crop_foreground(self, image):

        params = self.config.foreground_cropping

        if not params["enabled"]:

            return image

        _, foreground = cv2.threshold(
            image,
            0,
            255,
            cv2.THRESH_BINARY_INV
            + cv2.THRESH_OTSU
        )

        coordinates = cv2.findNonZero(
            foreground
        )

        if coordinates is None:

            return image

        x, y, width, height = (
            cv2.boundingRect(coordinates)
        )

        margin = int(
            params["margin"]
        )

        image_height, image_width = image.shape[:2]

        x_start = max(0, x - margin)

        y_start = max(0, y - margin)

        x_end = min(
            image_width,
            x + width + margin
        )

        y_end = min(
            image_height,
            y + height + margin
        )

        cropped_image = image[
            y_start:y_end,
            x_start:x_end
        ]

        return cropped_image


    # 13. Resize and preserve aspect ratio

    def resize_and_pad(self, image):

        params = self.config.image

        target_height = int(
            params["target_height"]
        )

        target_width = int(
            params["target_width"]
        )

        padding_value = int(
            params["padding_value"]
        )

        height, width = image.shape[:2]

        interpolation_methods = {
            "area": cv2.INTER_AREA,
            "linear": cv2.INTER_LINEAR,
            "cubic": cv2.INTER_CUBIC,
            "nearest": cv2.INTER_NEAREST
        }

        if params["preserve_aspect_ratio"]:

            scale = min(
                target_width / width,
                target_height / height
            )

            if not params["allow_upscaling"]:

                scale = min(scale, 1.0)

            new_width = max(
                1,
                round(width * scale)
            )

            new_height = max(
                1,
                round(height * scale)
            )

        else:

            new_width = target_width

            new_height = target_height

        if (
            new_width < width
            or new_height < height
        ):

            interpolation = interpolation_methods[
                params["downscale_interpolation"]
            ]

        else:

            interpolation = interpolation_methods[
                params["upscale_interpolation"]
            ]

        resized_image = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=interpolation
        )

        # Calculate padding

        top = (
            target_height - new_height
        ) // 2

        bottom = (
            target_height - new_height - top
        )

        left = (
            target_width - new_width
        ) // 2

        right = (
            target_width - new_width - left
        )

        padded_image = cv2.copyMakeBorder(
            resized_image,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=padding_value
        )

        return padded_image


    # 14. Complete image preprocessing

    def preprocess_image(self, image_path):

        image = self.read_image(
            image_path
        )

        if self.config.grayscale["enabled"]:

            image = self.convert_to_grayscale(
                image
            )

        image = self.reduce_noise(image)

        image = self.enhance_contrast(image)

        image = self.apply_thresholding(image)

        image = self.apply_morphology(image)

        image = self.crop_foreground(image)

        image = self.resize_and_pad(image)

        expected_shape = (
            self.config.image["target_height"],
            self.config.image["target_width"]
        )

        if image.shape != expected_shape:

            raise ValueError(
                f"Unexpected image shape: {image.shape}"
            )

        return image.astype(np.uint8)


    # 15. Process individual dataset split with durable restart support

    def _file_stamp(self, path):
        stat = Path(path).stat()
        return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]

    def _read_processed_png(self, path):
        with Image.open(path) as existing:
            existing.load()
            if existing.format != "PNG" or existing.mode != "L":
                raise ValueError(f"Unexpected PNG mode/format: {path}")
            array = np.array(existing)

        expected_shape = (
            int(self.config.image["target_height"]),
            int(self.config.image["target_width"])
        )
        if array.shape != expected_shape or array.dtype != np.uint8:
            raise ValueError(f"Unexpected processed image shape/type: {path}")
        return array

    def _atomic_save_png(self, image, path):
        # Write to the same directory; only replace after encoding succeeds.
        fd, temporary = tempfile.mkstemp(
            prefix=".writerlens-", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(fd, "wb") as file:
                Image.fromarray(image).save(file, format="PNG")
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _atomic_json(self, data, path):
        fd, temporary = tempfile.mkstemp(
            prefix=".writerlens-", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(data, file, indent=4)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _transformation_signature(self):
        # Bump the version if the preprocessing algorithm itself changes.
        # Exclude purely operational controls such as batch size.
        settings = {
            "algorithm_version": "writerlens-grayscale-v1",
            "opencv": cv2.__version__,
            "pillow": PIL.__version__,
            "numpy": np.__version__,
            "category": self.config.dataset["primary_category"],
            "image": self.config.image,
            "grayscale": self.config.grayscale,
            "noise_reduction": self.config.noise_reduction,
            "contrast_enhancement": self.config.contrast_enhancement,
            "thresholding": self.config.thresholding,
            "morphology": self.config.morphology,
            "foreground_cropping": self.config.foreground_cropping,
            "deskewing": self.config.deskewing
        }
        payload = json.dumps(settings, sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _output_path(self, row, split):
        output_directories = {
            "train": self.config.train_dir,
            "validation": self.config.validation_data_dir,
            "test": self.config.test_dir
        }
        return (
            output_directories[split] / "images" / str(row.Writer_ID)
            / (Path(row.Image_Name).stem + ".png")
        )

    def _metadata_record(self, row, split, output_path):
        return {
            "Split": split,
            "Original_Split": row.Original_Split,
            "Writer_ID": int(row.Writer_ID),
            "Category": row.Category,
            "Parent_Page_ID": row.Parent_Page_ID,
            "Image_Name": row.Image_Name,
            "Original_Image_Path": row.Image_Path,
            "Processed_Image_Path": str(
                output_path.relative_to(self.config.processed_data_dir)
            ),
            "Original_Width": int(row.Width),
            "Original_Height": int(row.Height),
            "Processed_Width": int(self.config.image["target_width"]),
            "Processed_Height": int(self.config.image["target_height"]),
            "Channels": 1
        }

    def process_split(self, df, split, connection):

        processed_records = []
        pixel_sum = 0.0
        pixel_squared_sum = 0.0
        pixel_count = 0

        # Progress is stored on disk, never in a large list of image arrays.
        cached_rows = dict(connection.execute(
            "SELECT output_path, record FROM image_checkpoint"
        ).fetchall())
        log_interval = max(1, int(self.config.processing.get("log_interval", 500)))
        checkpoint_interval = max(
            1, int(self.config.processing.get("checkpoint_interval", 25))
        )
        pending_checkpoints = 0

        for index, row in enumerate(df.itertuples(index=False), start=1):
            output_path = self._output_path(row, split)
            output_key = str(output_path.resolve())
            source_path = Path(row.Image_Path)

            try:
                source_stamp = self._file_stamp(source_path)
                source_key = str(source_path.resolve())

                try:
                    output_stamp = self._file_stamp(output_path)
                except FileNotFoundError:
                    output_stamp = None

                cached = json.loads(cached_rows[output_key]) if output_key in cached_rows else None

                valid_cache = (
                    cached is not None
                    and output_stamp is not None
                    and cached["signature"] == self.signature
                    and cached["source_path"] == source_key
                    and cached["source_stamp"] == source_stamp
                    and cached["output_stamp"] == output_stamp
                    and cached["split"] == split
                )

                if valid_cache:
                    # Verified on a previous run; unchanged source and output.
                    stats = cached["statistics"]
                    self.run_counts["checkpoint_reused"] += 1

                else:
                    # A bounded amount of expensive image work per execution.
                    if self.work_limit and self.work_this_run >= self.work_limit:
                        self.run_counts["deferred"] += 1
                        continue

                    self.work_this_run += 1
                    image = self.preprocess_image(source_path)
                    output_path.parent.mkdir(parents=True, exist_ok=True)

                    if output_stamp is not None:
                        try:
                            existing_image = self._read_processed_png(output_path)
                        except (OSError, SyntaxError) as error:
                            # A permission or disk error is not a corrupt PNG.
                            if isinstance(error, OSError) and error.errno is not None:
                                raise
                            # Unreadable/truncated output: recreate from source.
                            logger.warning(f"Repairing unreadable PNG: {output_path}: {error}")
                            self._atomic_save_png(image, output_path)
                            self.run_counts["repaired"] += 1
                        except ValueError:
                            if not self.config.processing["overwrite_existing"]:
                                raise
                            self._atomic_save_png(image, output_path)
                            self.run_counts["replaced"] += 1
                        else:
                            if np.array_equal(existing_image, image):
                                self.run_counts["legacy_verified"] += 1
                            elif self.config.processing["overwrite_existing"]:
                                self._atomic_save_png(image, output_path)
                                self.run_counts["replaced"] += 1
                            else:
                                raise ValueError(
                                    "Existing PNG differs from current preprocessing. "
                                    "Review settings before enabling overwrite: "
                                    f"{output_path}"
                                )
                    else:
                        self._atomic_save_png(image, output_path)
                        self.run_counts["new_images"] += 1

                    if self._file_stamp(source_path) != source_stamp:
                        raise RuntimeError(f"Source changed during processing: {source_path}")

                    # Training-only moments of the saved uint8 grayscale image.
                    stats = {"pixel_sum": 0.0, "pixel_squared_sum": 0.0, "pixel_count": 0}
                    if split == "train":
                        normalized = image.astype(np.float64) / 255.0
                        stats = {
                            "pixel_sum": float(normalized.sum()),
                            "pixel_squared_sum": float(np.square(normalized).sum()),
                            "pixel_count": int(normalized.size)
                        }

                    record = {
                        "signature": self.signature,
                        "source_path": source_key,
                        "source_stamp": source_stamp,
                        "output_stamp": self._file_stamp(output_path),
                        "split": split,
                        "statistics": stats
                    }
                    connection.execute(
                        "INSERT OR REPLACE INTO image_checkpoint "
                        "(output_path, record) VALUES (?, ?)",
                        (output_key, json.dumps(record))
                    )
                    pending_checkpoints += 1

                    if pending_checkpoints >= checkpoint_interval:
                        connection.commit()
                        pending_checkpoints = 0

                    # Let the OS schedule other work on a resource-limited laptop.
                    if self.work_this_run % 100 == 0:
                        time.sleep(0.05)

                processed_records.append(
                    self._metadata_record(row, split, output_path)
                )
                pixel_sum += stats["pixel_sum"]
                pixel_squared_sum += stats["pixel_squared_sum"]
                pixel_count += stats["pixel_count"]

            except (sqlite3.Error, MemoryError):
                # A broken checkpoint or exhausted memory is not an image error.
                raise
            except Exception as error:
                self.processing_errors.append({
                    "Split": split,
                    "Image_Name": row.Image_Name,
                    "Image_Path": row.Image_Path,
                    "Error": str(error)
                })
                logger.exception(f"Image processing failed: {row.Image_Name}")

                # Stop rather than flooding a full disk with further writes.
                if isinstance(error, OSError) and error.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)):
                    raise

            if index % log_interval == 0:
                logger.info(
                    f"{split}: {len(processed_records)}/{len(df)} verified; "
                    f"{self.work_this_run} image operations this run"
                )

        connection.commit()

        columns = [
            "Split", "Original_Split", "Writer_ID", "Category", "Parent_Page_ID",
            "Image_Name", "Original_Image_Path", "Processed_Image_Path",
            "Original_Width", "Original_Height", "Processed_Width",
            "Processed_Height", "Channels"
        ]
        processed_df = pd.DataFrame(processed_records, columns=columns)

        logger.info(f"{split}: {len(processed_df)}/{len(df)} verified.")

        return processed_df, {
            "pixel_sum": float(pixel_sum),
            "pixel_squared_sum": float(pixel_squared_sum),
            "pixel_count": int(pixel_count)
        }


    # 16. Calculate normalization statistics

    def calculate_normalization_statistics(
        self,
        statistics
    ):

        pixel_count = statistics[
            "pixel_count"
        ]

        if pixel_count == 0:

            raise ValueError(
                "No training pixels available."
            )

        mean = (
            statistics["pixel_sum"]
            / pixel_count
        )

        variance = (
            statistics["pixel_squared_sum"]
            / pixel_count
        ) - mean ** 2

        std = np.sqrt(
            max(variance, 0.0)
        )

        normalization_statistics = {

            "source_split": "train",

            "color_mode": "grayscale",

            "pixel_range": [0.0, 1.0],

            "mean": float(mean),

            "std": float(std),

            "pixel_count": int(pixel_count)
        }

        with open(
            self.config.normalization_statistics_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                normalization_statistics,
                file,
                indent=4
            )

        return normalization_statistics


    # 17. Save processed metadata

    def save_metadata(self, datasets):

        metadata_paths = {

            "train":
                self.config.train_metadata_file,

            "validation":
                self.config.validation_metadata_file,

            "test":
                self.config.test_metadata_file
        }

        for split, df in datasets.items():

            df.to_csv(
                metadata_paths[split],
                index=False
            )

        manifest_df = pd.concat(
            datasets.values(),
            ignore_index=True
        )

        manifest_df.to_csv(
            self.config.processed_image_manifest_file,
            index=False
        )

        logger.info(
            "Processed image metadata saved."
        )

        return manifest_df


    # 18. Generate transformation reports

    def generate_reports(
        self,
        datasets,
        normalization_statistics
    ):

        split_summary = []

        writer_audit = []

        for split, df in datasets.items():

            split_summary.append({

                "Split": split,

                "Image_Count": int(len(df)),

                "Writer_Count": int(
                    df["Writer_ID"].nunique()
                )
            })

            for writer_id, group in df.groupby(
                "Writer_ID"
            ):

                writer_audit.append({

                    "Split": split,

                    "Writer_ID": int(writer_id),

                    "Image_Count": int(len(group))
                })

        pd.DataFrame(
            split_summary
        ).to_csv(
            self.config.dataset_split_summary_file,
            index=False
        )

        pd.DataFrame(
            writer_audit
        ).to_csv(
            self.config.writer_split_audit_file,
            index=False
        )

        pd.DataFrame(
            self.excluded_images,
            columns=[
                "Split",
                "Image_Name",
                "Image_Path",
                "Reason"
            ]
        ).to_csv(
            self.config.excluded_images_file,
            index=False
        )

        pd.DataFrame(
            self.processing_errors,
            columns=[
                "Split",
                "Image_Name",
                "Image_Path",
                "Error"
            ]
        ).to_csv(
            self.config.image_processing_errors_file,
            index=False
        )

        summary = {

            "dataset": "CVL",

            "phase": "Data Transformation",

            "primary_category":
                self.config.dataset[
                    "primary_category"
                ],

            "target_height":
                self.config.image[
                    "target_height"
                ],

            "target_width":
                self.config.image[
                    "target_width"
                ],

            "color_mode": "grayscale",

            "total_processed_images": int(
                sum(
                    len(df)
                    for df in datasets.values()
                )
            ),

            "excluded_images":
                len(self.excluded_images),

            "processing_errors":
                len(self.processing_errors),

            "writer_overlap": 0,

            "dataset_splits": split_summary,

            "normalization":
                normalization_statistics,

            "status": (
                "COMPLETED"
                if not self.processing_errors
                else "COMPLETED_WITH_ERRORS"
            )
        }

        logger.info(
            "Data Transformation reports generated."
        )

        return summary


    # 19. Execute complete Data Transformation

    def transform_data(self):

        logger.info(
            "Starting Data Transformation."
        )

        self.excluded_images = []

        self.processing_errors = []

        # Invalidate any earlier completion marker before starting a run.
        self.config.reports_dir.mkdir(parents=True, exist_ok=True)
        self._atomic_json(
            {"dataset": "CVL", "phase": "Data Transformation", "status": "IN_PROGRESS"},
            self.config.preprocessing_summary_file
        )

        # Validate currently supported configuration

        if (
            self.config.image["color_mode"]
            != "grayscale"
            or not self.config.grayscale["enabled"]
        ):

            raise ValueError(
                "Current baseline requires grayscale images."
            )

        if self.config.deskewing["enabled"]:

            raise NotImplementedError(
                "Deskewing requires a separate experiment."
            )

        if (
            self.config.quality["use_xml_coordinates"]
            or self.config.quality["use_xml_dimensions"]
        ):

            raise ValueError(
                "XML geometry alignment is not verified."
            )

        if (
            self.config.image["output_format"] != "png"
            or not self.config.processing["save_processed_images"]
            or not self.config.processing["save_metadata"]
        ):

            raise ValueError(
                "Current baseline requires PNG images and metadata."
            )

        # Load data

        (
            image_df,
            resolved_df,
            writer_df,
            quality_df,
            eda_report
        ) = self.load_data()

        # Prepare metadata

        df = self.prepare_data(
            image_df,
            resolved_df
        )

        # Filter invalid records

        df = self.filter_data(
            df,
            quality_df
        )

        # Split dataset

        datasets = self.split_data(df)

        # Validate writer-independent splits

        self.validate_splits(datasets)

        # Reject any output-name collision before touching images.
        expected_paths = [
            str(self._output_path(row, split).resolve())
            for split, split_df in datasets.items()
            for row in split_df.itertuples(index=False)
        ]
        if len(set(os.path.normcase(path) for path in expected_paths)) != len(expected_paths):
            raise ValueError("Multiple input records would write the same PNG.")

        expected_count = sum(len(split_df) for split_df in datasets.values())
        processed_datasets = {}
        training_statistics = None

        checkpoint_path = self.config.root_dir / "image_checkpoint.sqlite3"
        self.config.root_dir.mkdir(parents=True, exist_ok=True)
        self.signature = self._transformation_signature()
        self.work_limit = int(self.config.processing.get("max_images_per_run", 1500))
        if self.work_limit < 0:
            raise ValueError("max_images_per_run must be zero or positive.")
        self.work_this_run = 0
        self.run_counts = {
            "checkpoint_reused": 0,
            "legacy_verified": 0,
            "new_images": 0,
            "repaired": 0,
            "replaced": 0,
            "deferred": 0
        }

        # Set a low OpenCV thread count; no multiprocessing.
        cv2.setNumThreads(max(1, int(self.config.processing.get("opencv_threads", 1))))
        logger.info(f"Checkpoint: {checkpoint_path}")
        logger.info(f"Maximum image operations this run: {self.work_limit or 'unlimited'}")

        # SQLite automatically rolls back an incomplete transaction after a crash.
        with closing(sqlite3.connect(checkpoint_path, timeout=30)) as connection:
            connection.execute("PRAGMA journal_mode=DELETE")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS image_checkpoint "
                "(output_path TEXT PRIMARY KEY, record TEXT NOT NULL)"
            )
            connection.commit()

            try:
                for split in self.split_names:
                    processed_df, statistics = self.process_split(
                        datasets[split], split, connection
                    )
                    processed_datasets[split] = processed_df

                    if split == "train":
                        training_statistics = statistics

            except (Exception, KeyboardInterrupt):
                # Preserve already verified records even on a controlled stop.
                connection.commit()
                raise

        total_processed = sum(len(df) for df in processed_datasets.values())
        remaining = expected_count - total_processed

        progress = {
            "dataset": "CVL",
            "phase": "Data Transformation",
            "status": "REQUIRES_REVIEW" if self.processing_errors else "PAUSED",
            "expected_images": int(expected_count),
            "total_processed_images": int(total_processed),
            "remaining_images": int(remaining),
            "excluded_images": len(self.excluded_images),
            "processing_errors": len(self.processing_errors),
            "writer_overlap": 0,
            "run_counts": self.run_counts,
            "checkpoint_file": str(checkpoint_path),
            "dataset_splits": [
                {
                    "Split": split,
                    "Image_Count": int(len(processed_datasets[split])),
                    "Expected_Images": int(len(datasets[split])),
                    "Writer_Count": int(processed_datasets[split]["Writer_ID"].nunique())
                }
                for split in self.split_names
            ]
        }

        # Save current errors even if the batch has not finished.
        pd.DataFrame(
            self.processing_errors,
            columns=["Split", "Image_Name", "Image_Path", "Error"]
        ).to_csv(self.config.image_processing_errors_file, index=False)

        # Do not publish final metadata or normalization until ALL images pass.
        if remaining or self.processing_errors:
            self._atomic_json(progress, self.config.preprocessing_summary_file)
            logger.info(f"Verified {total_processed}/{expected_count}; {remaining} remaining.")
            return progress

        for split in self.split_names:
            expected_sources = set(datasets[split]["Image_Path"])
            actual_sources = set(processed_datasets[split]["Original_Image_Path"])
            if expected_sources != actual_sources:
                raise ValueError(f"Processed records do not match the expected {split} split.")

        self.validate_splits(processed_datasets)

        normalization_statistics = self.calculate_normalization_statistics(
            training_statistics
        )
        expected_training_pixels = (
            len(datasets["train"])
            * int(self.config.image["target_height"])
            * int(self.config.image["target_width"])
        )
        if normalization_statistics["pixel_count"] != expected_training_pixels:
            raise ValueError("Training normalization pixel count is incorrect.")

        self.save_metadata(processed_datasets)
        summary = self.generate_reports(processed_datasets, normalization_statistics)
        summary.update({
            "expected_images": int(expected_count),
            "remaining_images": 0,
            "run_counts": self.run_counts,
            "checkpoint_file": str(checkpoint_path)
        })
        self._atomic_json(summary, self.config.preprocessing_summary_file)

        logger.info("Data Transformation completed.")
        return summary
