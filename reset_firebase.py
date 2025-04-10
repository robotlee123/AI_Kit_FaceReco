import firebase_admin
from firebase_admin import credentials
from firebase_admin import db as dbf

databaseURL = "https://face-gps-track-default-rtdb.asia-southeast1.firebasedatabase.app/"
cred = credentials.Certificate('/home/binusaso/Desktop/AI_Kit_FaceReco/face-gps-track-firebase-adminsdk-fbsvc-9a6a2c59ff.json')
firebase_admin.initialize_app(cred, {
    'databaseURL': databaseURL
})

ref = dbf.reference('/')

ref.set({})