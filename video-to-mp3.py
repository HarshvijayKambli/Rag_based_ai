import os
import subprocess

files = os.listdir('videos')

for file in files:
    if '(' in file and ')' in file:
        tutorial_name = file.split('(')[1].split(')')[0]
        file_extension = file.split('(')[0]
        print(f"{tutorial_name} {file_extension}")
    else:
        print(f"Skipping: {file}")  
    subprocess.run(['ffmpeg','-i',f'videos/{file}',f'audios/{tutorial_name}_{file_extension}.mp3'])


#ffmpeg -i "videoplayback (1).mp4" t 10 "1.mp3" -cmd
