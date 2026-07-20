import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI(title="Image QA API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ImageRequest(BaseModel):
    image_base64: str
    question: str


@app.get("/")
def root():
    return {"status": "running"}


@app.post("/answer-image")
async def answer_image(req: ImageRequest):

    image_url = f"data:image/png;base64,{req.image_base64}"

    response = client.responses.create(
        model="gpt-5.5",
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "You are an OCR and document question answering assistant.\n"
                            "Read the image carefully.\n"
                            "Return ONLY the requested answer.\n"
                            "If numeric, return only the number.\n"
                            "Do not include units or currency symbols."
                        ),
                    },
                    {
                        "type": "input_image",
                        "image_url": image_url,
                    },
                    {
                        "type": "input_text",
                        "text": req.question,
                    },
                ],
            }
        ],
    )

    return {
        "answer": response.output_text.strip()
    }