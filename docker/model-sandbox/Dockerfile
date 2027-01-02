# The model sandbox: Python with the packages a model may import (the Mac has most of them, in
# the same versions), plus the runner. judge.py starts it with the locks on and hands it model.py and the month
# folders that hold only days a model may know before the first scored one, all read-only.
FROM python:3.12-slim
# libgomp1 is the library LightGBM runs its threads with. This image does not come with it.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==2.2.3 pandas==2.2.3 pyarrow==26.0.1 \
    scipy==1.15.2 scikit-learn==1.10.0 lightgbm==4.7.0
COPY runner.py /sandbox/runner.py
# A model that runs for 30 minutes is stopped, and the judge reports a crash.
ENTRYPOINT ["timeout", "1800", "python", "/sandbox/runner.py"]
