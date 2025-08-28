import requests
import base64
from PIL import Image
import io

# Call your FastAPI endpoint
url = "http://127.0.0.1:8000/upload_csv/"
files = {'file': open('Titanic-Dataset.csv', 'rb')}
data = {'target_col': 'SomeColumn'}  # optional
response = requests.post(url, files=files, data=data)

result = response.json()

# Decode and view correlation heatmap
plot_base64 = result["plots_base64"]["correlation_heatmap"]
plot_bytes = base64.b64decode(plot_base64)
image = Image.open(io.BytesIO(plot_bytes))
image.show()
