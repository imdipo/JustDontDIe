import json
import requests

# Load your scraped data
with open("teen_psychology_articles.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Loaded {len(data)} articles")

# Your Modal endpoint (ganti dengan URL deployment kamu)
endpoint = "https://your-username--mental-health-chat-ingest-scraped-data.modal.run"

# Send to RAG system
response = requests.post(endpoint, json=data)

if response.status_code == 200:
    result = response.json()
    if result.get("success"):
        print("✅ Data berhasil di-ingest!")
        print(f"📄 {result.get('message')}")
    else:
        print(f"❌ Error: {result.get('error')}")
else:
    print(f"❌ HTTP Error: {response.status_code}")
    print(response.text)