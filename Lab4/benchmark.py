from Woziński_Woźniak import pick_gender
from pathlib import Path
    
wynik=0
false_picks=[]
folder = Path("trainall")
pliki_wav = [p.name for p in folder.glob("*.wav")]

for file in pliki_wav:
    print(f"Uruchamiam test dla pliku: {file}")
    full_file_name = "trainall/"+file
    gender,_=pick_gender(full_file_name)
    print(f"Przewidywana płeć: {gender}")
    file_gender = "M" if "M" in file else "K"
    
    if gender==file_gender:
        wynik+=1
        print("Odgadnieto poprawnie")
    else:
        print("Nieprawidlowy wybor")
        false_picks.append(file)
    
print("Koniec testu wyniki")
print(f"Liczba wgranych plikow: {len(pliki_wav)}")
print(f"Liczba odgadnietych płci: {wynik}")
print(f"Wynik procentowy {round(wynik/len(pliki_wav),2)*100}%")
print(f"Lista niepoprawnych odgadnieć")
if len(false_picks)>0:
    for file in false_picks:
        print(file)
    
    
    
    
     

