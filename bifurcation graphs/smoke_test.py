import os
import sys
import traceback

print('python', sys.executable)
try:
    import numpy
    import matplotlib
    from PIL import Image
    import torch
    print('imports ok', numpy.__version__, matplotlib.__version__, torch.__version__)
except Exception as exc:
    print('IMPORT_ERROR', repr(exc))
    traceback.print_exc()

try:
    import train_pipeline
    print('train_pipeline import ok')
except Exception as exc:
    print('TRAIN_PIPELINE_IMPORT_ERROR', repr(exc))
    traceback.print_exc()
