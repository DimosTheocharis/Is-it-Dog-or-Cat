# Is it a Dog or a Cat?

![The app says that the uploaded photo is a dog](docs/app.png)

A small web app that tells you if a photo shows a dog or a cat.

Upload a photo and the app gives you the answer. If the photo shows something else, it tells you that too.

**[Try it here](https://is-it-dog-or-cat.streamlit.app/)**

The app goes to sleep when nobody has used it for a while, because it runs on a free service. If you see this page, click the blue button and wait a little until the app opens:

<img src="docs/sleeping.png" alt="The app is asleep. The blue button says: Yes, get this app back up!" width="400">

The web page is made with Streamlit and the server with FastAPI. The convolutional neural network is built with PyTorch, and a second model, [DINOv2](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m), spots the photos that are not dogs or cats. The server runs on Google Cloud Run, inside a Docker container.

## How it works

1. You upload a photo on the web page.
2. The app checks if the photo looks like a dog or a cat at all.
3. If it does, a neural network decides which one it is and how sure it is.

I trained the neural network from scratch using about 25,000 photos of cats and dogs from the [Microsoft Cats vs Dogs dataset](https://www.kaggle.com/datasets/shaunthesheep/microsoft-catsvsdogs-dataset). It gets about 98 out of 100 new photos right. You can find the training code here: [Dogs-Cats-CNN](https://github.com/DimosTheocharis/Dogs-Cats-CNN).

## What if it's not a dog or a cat?

The neural network only knows two answers: dog or cat. So when it saw a hot dog, it was 99.9% sure it was a dog.

| Before | After |
|---|---|
| ![The app says the hot dog is a dog](docs/before.png) | ![The app says the hot dog is not a dog or a cat](docs/after.png) |

To fix this, the app now compares every photo with 2,000 photos of real cats and dogs. If it doesn't look similar enough to them, the app says it's something else.

The comparison uses [DINOv2](https://github.com/facebookresearch/dinov2), a model by Meta that turns each photo into a list of numbers. Similar photos get similar numbers.

### The score

Every photo gets a score that says how much it looks like a real cat or dog:

1. DINOv2 Small turns the photo into 384 numbers.
2. The app compares them with the numbers of 1,000 cat photos and 1,000 dog photos, using cosine similarity. The closer to 1, the more alike two photos are.
3. The score is the average similarity with the **5 most similar** photos.

If the score is above **0.25**, the photo goes to the neural network. If not, it's an outlier, which means it's something other than a dog or a cat.

| Photo | Score | Is it an outlier? | Comment |
|---|---|---|---|
| <img src="docs/cat.jpg" alt="Cat" width="150"> | 0.76 | No | A clear photo of a cat's face |
| <img src="docs/dog1.jpeg" alt="Dog" width="150"> | 0.63 | No | The dog is big and easy to see |
| <img src="docs/dog_poster.jpeg" alt="Movie poster with a dog" width="150"> | 0.39 | No | A movie poster, but the dog is still recognized |
| <img src="docs/wild_dog.jpg" alt="African wild dog" width="150"> | 0.38 | No | A wild animal that looks a lot like a dog |
| <img src="docs/horse.jpeg" alt="Horse" width="150"> | 0.20 | Yes | Four legs and fur, but not similar enough |
| <img src="docs/tree.jpeg" alt="Tree" width="150"> | 0.15 | Yes | No animal here, so the score is low |
| <img src="docs/hotdog.jpg" alt="Hot dog" width="150"> | 0.13 | Yes | A dog only by name, with the lowest score |

## Built with

- **Web page:** Streamlit
- **Server:** FastAPI, on Google Cloud Run
- **Models:** PyTorch

## Deployment

The app is online at https://is-it-dog-or-cat.streamlit.app/

It has two parts:

- **The web page** runs on Streamlit Community Cloud. It updates by itself when the code on GitHub changes.
- **The server** runs on Google Cloud Run. It holds the models and gives the answers.

When you upload a photo, the web page sends it to the server and shows you the answer. If nobody has used the app for a while, the first answer can take a bit longer, because the server has to start.

## Run it on your computer

You need Python 3.14.

Start the server:

```
cd backend
pip install -r requirements.txt
fastapi dev main.py
```

Then open a second terminal and start the web page:

```
cd frontend
pip install -r requirements.txt
streamlit run app.py
```

The page opens at http://localhost:8501.
