"""Rebuild and verify the data_processed_v2 bundle (cmapss-v2, cwru-v2, psm-old)."""

import argparse
import json

from common import BUNDLE, write_json
from prepare_cmapss_v2 import prepare as prepare_cmapss
from prepare_cwru_v2 import prepare as prepare_cwru
from prepare_psm_old import prepare as prepare_psm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-tables', action='store_true')
    args = parser.parse_args()
    summaries = {
        'cmapss-v2': prepare_cmapss(),
        'cwru-v2': prepare_cwru(refresh_tables=args.refresh_tables),
        'psm-old': prepare_psm(),
    }
    verification = {
        'status': 'verified',
        'bundle': str(BUNDLE),
        'physical_path': str(BUNDLE.resolve()),
        'datasets': {
            name: {
                key: value[key]
                for key in ('x_train_shape', 'y_train_shape', 'x_test_shape', 'y_test_shape', 'array_sha256')
            }
            for name, value in summaries.items()
        },
    }
    write_json(BUNDLE / 'verification.json', verification)
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()
