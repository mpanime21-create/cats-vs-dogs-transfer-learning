# Cats vs Dogs with Transfer Learning

We fine-tuned a pre-trained **ResNet18** to classify cat and dog photos, compared it with a **CNN trained from scratch**, and deployed the model as an **API on localhost** with FastAPI.

## Results

Both models were trained on the same 2,000 photos for 5 epochs and tested on the same 1,000 unseen photos.

| Model | Train accuracy | Test accuracy |
|---|---|---|
| CNN from scratch | 66.8% | 70.5% |
| ResNet18 fine-tuned | 97.7% | **93.6%** |

ResNet18 is 23 points more accurate because it starts with features learned from 1.2 million ImageNet photos, while the scratch CNN has to learn everything from our 2,000 photos.

## Files

| File | What it is |
|---|---|
| `Deep_Learing_Group_Project.ipynb` | The full project: data, both models, training, comparison and the Gradio demo (run in Google Colab with a GPU) |
| `app.py` | The API that serves our trained ResNet18 on localhost |
| `resnet_cats_dogs.pth` | The trained model weights (download from **Releases**) |

## How to run the API

1. Download `resnet_cats_dogs.pth` from the **Releases** page and put it in the same folder as `app.py`.
2. Install the libraries:
3. Start the API:
4. Open **http://localhost:8000/docs**, click **POST /predict** → **Try it out**, choose a photo and click **Execute**.

Example answer:
```json
{"prediction": "cat", "cat": 0.976, "dog": 0.024}
```

## Limitation we found

Both models work well on real photos, but accuracy drops a lot on cartoon and anime drawings (both models called an anime cat a dog). They were trained only on real photos, and CNNs rely heavily on texture like fur, which drawings don't have. Adding drawings to the training data would likely fix this.

## Team

- Azim Mirjalilov
- Abdulhamid Toshpo’latov
- Al-Aziz Djamalov
- Jaloliddin Musaev
