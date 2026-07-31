from pyngrok import ngrok
import time

try:
    public_url = ngrok.connect(5000)
    print(f"\n=======================================================")
    print(f"SUCCESS! Send this link to your sister:")
    print(f"{public_url}")
    print(f"=======================================================\n")
    
    ngrok_process = ngrok.get_ngrok_process()
    ngrok_process.proc.wait()
except Exception as e:
    print(f"Error starting ngrok: {e}")
