# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import csv
from collections import Counter
from decimal import Decimal
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOTA_ROOTS = {
    '1.0': PROJECT_ROOT / 'data/DOTA_1_0',
    '1.5': PROJECT_ROOT / 'data/DOTA_1_5',
    '2.0': PROJECT_ROOT / 'data/DOTA_2_0',
}
OUTPUT_DIR = PROJECT_ROOT / 'work_dirs/dota_area_statistics'
LABEL_DIRS = ('train/labelTxt', 'val/labelTxt')


class DotaAreaStatistics:

    def __init__(self, dataset_root, output_path):
        self.dataset_root = dataset_root
        self.output_path = output_path

    def run(self):
        if not self.dataset_root.is_dir():
            raise FileNotFoundError(f'Dataset not found: {self.dataset_root}')

        annotation_paths = []
        for label_dir in LABEL_DIRS:
            split_paths = sorted(
                path for path in (self.dataset_root / label_dir).rglob('*.txt')
                if path.is_file())
            print(f'{label_dir}: {len(split_paths):,} annotation files')
            annotation_paths.extend(split_paths)
        if not annotation_paths:
            label_dirs = ', '.join(LABEL_DIRS)
            raise FileNotFoundError(
                f'No .txt annotations under {self.dataset_root} '
                f'in {label_dirs}')

        counts = Counter()
        for path in annotation_paths:
            counts.update(self._read_areas(path))

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(('area_px2', 'object_count'))
            writer.writerows((format(area, 'f'), count)
                             for area, count in sorted(counts.items()))

        print(f'{len(annotation_paths):,} annotation files, '
              f'{sum(counts.values()):,} objects, '
              f'{len(counts):,} distinct areas')
        print(f'Saved to {self.output_path}')

    @staticmethod
    def _read_areas(path):
        with path.open(encoding='utf-8-sig') as f:
            for line_number, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                if line.lower().startswith(('imagesource:', 'gsd:')):
                    continue

                fields = line.split()
                try:
                    if len(fields) < 9:
                        raise ValueError('Expected 8 coordinates and a class')
                    coords = [Decimal(value) for value in fields[:8]]
                    if not all(value.is_finite() for value in coords):
                        raise ValueError('Coordinates must be finite')
                except (ArithmeticError, ValueError) as error:
                    location = f'{path}:{line_number}'
                    raise ValueError(f'{location}: {error}') from error

                # Shoelace formula for the four annotated vertices.
                x = coords[::2]
                y = coords[1::2]
                twice_area = sum(x[i - 1] * y[i] - x[i] * y[i - 1]
                                 for i in range(4))
                yield abs(twice_area) / 2


def main():
    parser = argparse.ArgumentParser(
        description='Count object areas from the DOTA training and validation '
        f'annotation directories only: {", ".join(LABEL_DIRS)}.')
    parser.add_argument('--dota-version', choices=DOTA_ROOTS, default='1.0')
    args = parser.parse_args()

    version = args.dota_version
    version_id = version.replace('.', '_')
    output_path = OUTPUT_DIR / f'dota_{version_id}_area_statistics.csv'
    try:
        DotaAreaStatistics(DOTA_ROOTS[version], output_path).run()
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
