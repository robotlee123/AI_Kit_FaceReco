'''
Python code that will rename a new face picture in the watched folder
incrementally. For example, if the folder already contains Edmond_1.jpg and
Edmond_2.jpg, the new Edmond picture will be renamed to Edmond_3.jpg.
'''
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import time
import os
import re

class NewFileHandler(FileSystemEventHandler):
    def on_created(self, event):
        if not event.is_directory:
            print(f"New file detected: {event.src_path}")
            self.rename_file(event.src_path)
            self.list_files(os.path.dirname(event.src_path))
    
    def list_files(self, directory):
        files = os.listdir(directory)
        print("Current files in directory:")
        for file in files:
            print(file)
    
    def rename_file(self, file_path):
        directory, filename = os.path.dirname(file_path), os.path.basename(file_path)
        name, ext = os.path.splitext(filename)
        
        existing_files = [f for f in os.listdir(directory) if f.startswith(name) and f.endswith(ext)]
        numbers = [int(re.search(r'_(\d+)', f).group(1)) for f in existing_files if re.search(r'_(\d+)', f)]
        new_number = max(numbers, default=0) + 1
        
        new_filename = f"{name}_{new_number}{ext}"
        new_file_path = os.path.join(directory, new_filename)
        
        os.rename(file_path, new_file_path)
        print(f"Renamed to: {new_filename}")

def monitor_directory(path):
    event_handler = NewFileHandler()
    observer = Observer()
    observer.schedule(event_handler, path, recursive=False)
    observer.start()
    print(f"Monitoring directory: {path}")
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    
    observer.join()

if __name__ == "__main__":
    directory_to_watch = "./web_app_v2/face_tracking_app/uploads"  # Change this to your target directory
    print("Initial files in directory:")
    for file in os.listdir(directory_to_watch):
        print(file)
    monitor_directory(directory_to_watch)
