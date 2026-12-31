"""Verify regenerated release tables."""
import sys
from pathlib import Path
import pandas as pd
for file in ('results.csv','paired.csv','variation.csv'):
    expected=pd.read_csv(Path(__file__).parent/file)
    actual=pd.read_csv(Path(sys.argv[1])/file)
    pd.testing.assert_frame_equal(actual,expected,atol=1e-6,rtol=1e-6)
    print('Verified',file,len(actual))
