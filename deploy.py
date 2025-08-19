import modal
from api.endpoints import app

def main():
    """Deploy the application"""
    print("Deploying Mental Health RAG System...")
    
    # Deploy to Modal
    with modal.deploy(app):
        print("✅ Deployment successful!")
        print("📡 Chat endpoint ready")
        print("📚 Data ingestion endpoint ready") 
        print("🏥 Health check endpoint ready")

if __name__ == "__main__":
    main()