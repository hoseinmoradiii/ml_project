installation

```bash
# create virtual environment
python3 -m venv .venv

# activate virtual environment
source .venv/bin/activate

# install requirements
pip install -r ./requirements.txt

# start the application
python3 src/app.py

# run unit tests
python3 -m unittest discover -s tests -v
```
