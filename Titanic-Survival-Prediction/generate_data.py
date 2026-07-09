"""One-time script to generate data/titanic.csv with synthetic Titanic data."""
import csv
import random
import os

random.seed(42)

MALE_FIRST   = ['James','John','Robert','Michael','William','David','Richard','Charles','Thomas','Daniel']
FEMALE_FIRST = ['Mary','Patricia','Jennifer','Linda','Barbara','Elizabeth','Susan','Jessica','Sarah','Karen']
LAST_NAMES   = ['Smith','Johnson','Williams','Brown','Jones','Garcia','Miller','Davis','Wilson','Taylor']
CABINS       = ['C85','C123','E46','G6','C103','D56','A5','B57','F33','']
TICKETS      = ['A5 21171','PC 17599','STON O2','113803','373450','PP 9549','113781','240276','349909','347742']
EMBARKED     = ['S','C','Q']

script_dir = os.path.dirname(os.path.abspath(__file__))
out_path   = os.path.join(script_dir, "data", "titanic.csv")
os.makedirs(os.path.join(script_dir, "data"), exist_ok=True)

rows = []
for i in range(1, 892):
    pclass   = random.choices([1, 2, 3], weights=[0.24, 0.21, 0.55])[0]
    sex      = random.choice(["male", "female"])
    age      = round(max(0.5, min(80.0, random.gauss(29, 14))), 1)
    sibsp    = random.choices([0,1,2,3,4,5], weights=[0.68,0.23,0.05,0.02,0.01,0.01])[0]
    parch    = random.choices([0,1,2,3],     weights=[0.76,0.13,0.09,0.02])[0]
    fare_b   = {1: 60, 2: 15, 3: 8}[pclass]
    fare     = round(abs(random.gauss(fare_b, fare_b * 0.6)), 2)
    embarked = random.choices(EMBARKED, weights=[0.72, 0.19, 0.09])[0]
    cabin    = random.choices(CABINS,   weights=[0.05]*9 + [0.55])[0]
    p        = 0.38
    if sex == "female": p += 0.35
    if pclass == 1:     p += 0.15
    elif pclass == 2:   p += 0.05
    if age < 16:        p += 0.10
    survived = 1 if random.random() < min(p, 0.95) else 0
    fn   = random.choice(MALE_FIRST if sex == "male" else FEMALE_FIRST)
    ln   = random.choice(LAST_NAMES)
    title = "Mr" if sex == "male" else "Miss"
    name  = f"{ln} {title} {fn}"
    rows.append([i, survived, pclass, name, sex, age, sibsp, parch,
                 random.choice(TICKETS), fare, cabin, embarked])

with open(out_path, "w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["PassengerId","Survived","Pclass","Name","Sex","Age",
                     "SibSp","Parch","Ticket","Fare","Cabin","Embarked"])
    writer.writerows(rows)

print(f"Wrote {len(rows)} rows to {out_path}  ({os.path.getsize(out_path):,} bytes)")
