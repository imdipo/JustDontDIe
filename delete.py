import modal

app = modal.App("delete-files")

volume = modal.Volume.lookup("mental-health-models")

@app.function(volumes={"/models": volume})
def delete_file():
    import os
    file_path = ["bahagia.gguf",
                 "cumulative.gguf",
                 "feminin.gguf",
                 "OpenMia-Indo-Mistral-7b-v4.Q4_K_M.gguf",
                 "sederhana.gguf"]
    
    result = []

    for file in file_path:
        path= f"/models/{file}"
        if os.path.exists(path):
            os.remove(path)
            result.append(f"{file} deleted")
        else:
            result.append(f"{file} not found")
    
    return result
