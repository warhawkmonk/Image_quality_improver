# %%
from PIL import Image
import requests
from io import BytesIO
import base64
from datasets import load_dataset
import json

# %% [markdown]
# # Function

# %%

ds = load_dataset("madebyollin/megalith-10m")

# %%
def image_to_base64(img: Image.Image, format="PNG"):
    buffer = BytesIO()
    img.save(buffer, format=format)
    img_bytes = buffer.getvalue()
    b64_string = base64.b64encode(img_bytes).decode("utf-8")
    return b64_string

# --- Decode: base64 string -> image ---
def base64_to_image(b64_string: str):
    img_bytes = base64.b64decode(b64_string)
    return Image.open(BytesIO(img_bytes))

# %%
n=len(ds['megalith']['url'])
image_dict = {}
for i in range(n):
    try:
        response = requests.get(ds['megalith']['url'][i])
        img = Image.open(BytesIO(response.content))
        b64_string = image_to_base64(img, format="PNG")
        image_dict[i] = b64_string
    except Exception as e:
        print(f"Error occurred while processing image {i}: {e}")
    if i%100 == 0:
        if len(image_dict) > 10:
            with open(f"image_folder/image_dict_{i}.json", "w") as f:
                json.dump(image_dict, f)
            image_dict = {}
        print(f"Processed {i} images")




# %%




# %%
from PIL import Image
import requests
from io import BytesIO
import base64
from datasets import load_dataset
import json

# %% [markdown]
# # Function

# %%

ds = load_dataset("madebyollin/megalith-10m")

# %%
def image_to_base64(img: Image.Image, format="PNG"):
    buffer = BytesIO()
    img.save(buffer, format=format)
    img_bytes = buffer.getvalue()
    b64_string = base64.b64encode(img_bytes).decode("utf-8")
    return b64_string

# --- Decode: base64 string -> image ---
def base64_to_image(b64_string: str):
    img_bytes = base64.b64decode(b64_string)
    return Image.open(BytesIO(img_bytes))

# %%
n=len(ds['megalith']['url'])
image_dict = {}
for i in range(n):
    try:
        response = requests.get(ds['megalith']['url'][i])
        img = Image.open(BytesIO(response.content))
        b64_string = image_to_base64(img, format="PNG")
        image_dict[i] = b64_string
    except Exception as e:
        print(f"Error occurred while processing image {i}: {e}")
    if i%100 == 0:
        if len(image_dict) > 10:
            with open(f"image_folder/image_dict_{i}.json", "w") as f:
                json.dump(image_dict, f)
            image_dict = {}
        print(f"Processed {i} images")




# %%



