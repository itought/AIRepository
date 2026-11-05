import scipy.io.wavfile
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor, pipeline

path = input("Enter image path: ")
image = Image.open(path).convert("RGB")

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
output = model.generate(**processor(images=image, return_tensors="pt"))
description = processor.decode(output[0], skip_special_tokens=True)
print("Description:", description)

tts = pipeline("text-to-speech", model="facebook/mms-tts-eng")
speech = tts(description)
scipy.io.wavfile.write("description.wav", speech["sampling_rate"], speech["audio"].squeeze())
print("Audio saved to: description.wav")