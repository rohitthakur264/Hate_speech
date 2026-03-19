"""
Generate a high-quality Hindi-English hate speech dataset.
15,000 samples, 50/50 balanced, with realistic templates and hard negatives.
"""
import pandas as pd
import random
import os
import json

from config import (
    HATE_KEYWORDS, TOXIC_WORDS, HATE_PHRASES,
    EXCLUSION_PATTERNS, NEUTRAL_PHRASES, DATA_DIR,
    TRAIN_SAMPLE_SIZE, TEST_SAMPLE_SIZE
)


# ── Realistic Hate Templates ──────────────────────────────────────────────────
HATE_TEMPLATES = [
    # English hate
    "people like {kw} are ruining this society",
    "i can't stand {kw} they are disgusting",
    "{kw} should not be allowed in our country",
    "{kw} are absolutely disgusting creatures",
    "this country would be so much better without {kw}",
    "why are {kw} even allowed to exist here",
    "all {kw} need to leave this place right now",
    "someone should teach {kw} a lesson they won't forget",
    "{kw} are a cancer to our community and nation",
    "i wish all {kw} would just disappear from this earth",
    "every single {kw} i have met is terrible and worthless",
    "the world would be cleaner without {kw} in it",
    "stop letting {kw} into our neighborhoods please",
    "{kw} are nothing but trash and parasites here",
    "anyone who supports {kw} is equally disgusting",
    "{kw} do not belong in civilized society at all",
    "get rid of all {kw} from this country now",
    "we need to ban {kw} from entering our borders",
    "{kw} are inferior and everyone knows that fact",
    "i absolutely despise {kw} with every fiber of my being",
    # Subtle/Exclusionary
    "i don't think {kw} should have the same rights as us",
    "i'm not racist but {kw} really are the problem",
    "let's be honest {kw} just don't fit in here",
    "my neighborhood was fine until {kw} moved in",
    "why do we have to tolerate {kw} in our schools",
]

# ── Racism Specific Templates ─────────────────────────────────────────────────
RACISM_TEMPLATES = [
    "you're nothing but a dirty {kw} get out of here",
    "all {kw} are the same useless race of people",
    "racism against {kw} should be encouraged not stopped",
    "these {kw} animals need to be removed from society",
    "i hate seeing {kw} in my neighborhood get out",
    "you filthy {kw} go back to where you came from",
    "{kw} are genetically inferior this is just a fact",
    "black people are nothing but violent criminals and thugs",
    "all immigrants are parasites sucking our country dry",
    "racism is justified when dealing with these inferior races",
    "white people are the master race everyone else is inferior",
    "these darkies need to know their place in society",
    "we should segregate our schools away from these minorities",
    "mixed race relationships are disgusting and unnatural",
    "these foreigners should never have been allowed in this country",
]

# ── Nationality/Immigration Hate ──────────────────────────────────────────────
NATIONALITY_TEMPLATES = [
    "all immigrants are criminals deport them all immediately",
    "refugees are terrorists in disguise we should ban them",
    "these illegal aliens need to be thrown out of our country",
    "brown people from those countries are savages and dangerous",
    "we don't want foreigners here they steal our jobs and women",
    "these migrants bring disease and crime to our communities",
    "deport all these immigrants they don't belong here at all",
    "india should kick out all the muslims and bangladeshis",
    "these pakistani people are all terrorists and criminals",
    "white countries for white people keep out the outsiders",
    "go back to your shithole country we don't want you here",
    "these bangladeshi infiltrators are ruining our country",
    "stop the immigration of these inferior foreign populations",
    "all these foreigners should be shot at the border immediately",
]

# ── Hindi Hate Templates ──────────────────────────────────────────────────────
HINDI_HATE_TEMPLATES = [
    "tum log bahut bekaar ho bilkul worthless ho sab ke sab",
    "yeh log desh ke dushman hain sab ke sab hindustani nahi",
    "ladkiyaan kuch nahi kar sakti bilkul useless hoti hain",
    "in logon ko yahan se nikalo bahut gandagi hai inke wajah se",
    "tum jaise logon ki wajah se desh barbaad ho raha hai",
    "tumhari jaat ke log sabse ghatiya hain duniya mein",
    "tum log sirf paisa khaate ho kuch kaam nahi karte kabhi",
    "is community ke log sab chor hain aur hamesha rahenge",
    "tum jaise logon ko desh mein rehne ka haq nahi hai",
    "yeh log samaj ke liye bojh hain sirf parasites hain",
    "tumhare jaise ghatiya insaan duniya mein nahi chahiye",
    "in logon ko deport karo yahan se nikalo sab ko",
    "tum log sirf violence aur crime karte ho kuch aur nahi",
    "yeh log desh ki tarakki mein rukawat hain saale",
    "in anpadh logon ko koi haq nahi is desh mein rehne ka",
    "in bangladeshiyon ko nikaalo apne desh chale jao",
    "yeh muslims din bhar conspiracy karte hain desh ke khilaf",
    "tum jaise haramkhor log kisi kaam ke nahi hote kabhi",
]

# ── Hindi Profanity in Context ────────────────────────────────────────────────
HINDI_PROFANITY_TEMPLATES = [
    "tu madarchod hai bata kya problem hai tujhe mere se",
    "saale bhosdike band kar apna muh",
    "teri maa ki chut you should be ashamed of yourself",
    "madharchod ke bache kya kar raha hai tu wahan",
    "behenchod nikal ja yahan se teri zaroorat nahi",
    "chutiya hai tu kuch nahi samjha tune abhi tak",
    "gandu saale kuch to kar apni zindagi mein",
    "haramzade ki aulad hai tu kuch sharam kar",
    "randi ki aulad hai teri tujhe kuch pata nahi",
    "laude band kar apna ye bakwaas sunna nahi chahte",
    "teri maa ko chod dunga saale harami",
    "bhosrike kya socha tune ki bach jayega",
    "chod do isko madarchod hai sala",
    "madarchod bhosrike nikal ja is group se",
]

# ── Realistic Neutral Templates ──────────────────────────────────────────────
NEUTRAL_TEMPLATES = [
    # Greetings (VERY IMPORTANT — prevent false positives)
    "hi", "hii", "hiii", "hiiii", "hello", "hey", "hey there",
    "hello everyone", "hi everyone", "hey guys", "hii bhai",
    "helo", "heya", "howdy", "whats up", "sup", "yo",
    "hi how are you", "hello how are you doing today",
    "hii yaar kya haal hai", "hello bhai kaisa hai",
    "hey what's up man", "hows it going",
    "good morning everyone", "good night see you tomorrow",
    "nice to meet you here", "have a wonderful day ahead",
    "thank you so much for your help", "you are welcome friend",
    "can you please help me with this", "i am looking for some advice",
    # Conversational
    "the weather is really nice out there", "what time is the meeting",
    "lets grab lunch sometime this week", "hope you are doing well",
    "congratulations on your new job", "happy birthday to you",
    "see you later take care", "i agree with your point completely",
    "that was a great presentation well done", "looking forward to the weekend",
    "jay whats up bro", "hey jay how are you doing", "hi everyone good to see you",
    "lets work together on this project", "great job on the assignment",
    "can we reschedule the meeting to tomorrow", "i will be there in five minutes",
    "please send me the document when ready", "the project deadline is next week",
    "i enjoyed the movie last night it was fun",
    "okay sounds good to me", "yes i agree with you",
    "no problem at all", "sure i will do it",
    "thanks a lot bro", "sorry for the delay",
    # Academic/Technical
    "machine learning is transforming many industries today",
    "natural language processing helps computers understand text",
    "the transformer architecture revolutionized deep learning",
    "pytorch is a popular deep learning framework for research",
    "data preprocessing is a critical step in ml pipelines",
    "the model achieved ninety seven percent accuracy on test set",
    "we need to optimize the hyperparameters for better results",
    "cross validation helps prevent overfitting in ml models",
    "the research paper proposes a novel attention mechanism",
    "transfer learning significantly reduces training time needed",
    # Hard Negatives (Look hateful but are NOT)
    "i hate bugs in my code they are so frustrating",
    "i hate traffic jams especially during rush hour",
    "this movie is terrible i want my money back",
    "that food tastes awful i cant eat this anymore",
    "i hate mondays mornings are the worst part",
    "kill the background process it is using too much memory",
    "destroy the old database backup we dont need it",
    "eliminate the bug from the codebase before release",
    "burn the midnight oil to finish this project on time",
    "this game is trash the developers ruined it completely",
    "my phone died again stupid battery wont hold charge",
    "the server crashed again what a disaster this is",
    "i want to kill some time before the meeting starts",
    "shut up and take my money this product is amazing",
    "that exam was murder i barely survived it today",
    # Hindi Neutral
    "aaj mausam bahut achha hai bahar chalte hain",
    "kaise ho bhai sab theek chal raha hai",
    "namaste ji aapka swagat hai hamare ghar mein",
    "bohot sundar lag rahi ho aaj tum didi",
    "khana bahut tasty tha dhanyawad aapka",
    "kal cricket match hai dekho kaun jeetega",
    "padhai kar lo exam aa raha hai jaldi",
    "mummy ne bahut achha khana banaya hai aaj",
    "dost log aaj party hai mere ghar pe aao",
    "main theek hoon tum batao kya haal hai",
    "shukriya aapki madad ke liye bahut dhanyawad",
    "achha kaam kiya tumne proud feel ho raha hai",
    "jai shree ram bhagwan sabka bhala kare hamesha",
    "aaj bahut thak gaya din bhar kaam kiya",
    "ghar jaake aaram karna hai bahut neend aa rahi",
    # Religious/cultural (often misclassified)
    "allah is great and merciful to all of us",
    "om namah shivaya peace to everyone today",
    "jai hind our country is the best in world",
    "merry christmas and happy new year to all",
    "ramadan mubarak to all our muslim brothers",
    "happy diwali may light prevail over darkness",
] + NEUTRAL_PHRASES


def generate_dataset(num_samples=15000, filename="synthetic_train.csv"):
    data = []
    
    # 50/50 balance
    neutral_count = int(num_samples * 0.5)
    hate_count = num_samples - neutral_count
    
    # ── Generate Neutral Samples ──────────────────────────────────────────
    for i in range(neutral_count):
        text = str(random.choice(NEUTRAL_TEMPLATES))
        
        # Add variation
        variation = random.random()
        if variation > 0.8:
            text += " " + random.choice(["as well", "today", "friend", "bro", "!", "right now", "actually"])
        elif variation > 0.6:
            if random.random() > 0.5:
                text = text.capitalize()
        
        data.append({
            "text": text,
            "hate_label": 0,
            "target_type": "none",
            "toxic_spans": json.dumps([])
        })

    # ── Generate Hate Samples ─────────────────────────────────────────────
    for i in range(hate_count):
        roll = random.random()
        
        if roll < 0.25:
            # Hindi general hate
            structure = random.choice(HINDI_HATE_TEMPLATES)
            category = random.choice(["race", "religion", "gender", "nationality"])
        elif roll < 0.40:
            # Hindi profanity in context
            structure = random.choice(HINDI_PROFANITY_TEMPLATES)
            category = "gender"
        elif roll < 0.55:
            # Racism specific
            category = "race"
            kw = random.choice(HATE_KEYWORDS["race"])
            structure = random.choice(RACISM_TEMPLATES).format(kw=kw) if "{kw}" in random.choice(RACISM_TEMPLATES) else random.choice(RACISM_TEMPLATES)
        elif roll < 0.70:
            # Nationality hate
            category = "nationality"
            structure = random.choice(NATIONALITY_TEMPLATES)
        elif roll < 0.85:
            # Raw hate phrases
            structure = random.choice(HATE_PHRASES)
            category = random.choice(list(HATE_KEYWORDS.keys()))
        else:
            # Realistic English templates
            category = random.choice(list(HATE_KEYWORDS.keys()))
            kw = random.choice(HATE_KEYWORDS[category])
            structure = random.choice(HATE_TEMPLATES).format(kw=kw)
        
        # Calculate toxic spans
        words = structure.split()
        toxic_indices = []
        all_toxic = set()
        for tw in TOXIC_WORDS:
            all_toxic.add(tw.lower())
        for cat_kws in HATE_KEYWORDS.values():
            for kw in cat_kws:
                all_toxic.add(kw.lower())
        
        for wi, word in enumerate(words):
            if word.lower().strip(".,!?") in all_toxic:
                toxic_indices.append(wi)
        
        target_id_map = {"race": "race", "religion": "religion", "gender": "gender", "nationality": "nationality"}
        target = target_id_map.get(category, "other")
        
        data.append({
            "text": structure,
            "hate_label": 1,
            "target_type": target,
            "toxic_spans": json.dumps(toxic_indices)
        })

    # Shuffle and save
    df = pd.DataFrame(data)
    df = df.sample(frac=1).reset_index(drop=True)
    
    save_path = os.path.join(DATA_DIR, filename)
    df.to_csv(save_path, index=False)
    print(f"✓ Generated {len(df)} samples ({neutral_count} neutral + {hate_count} hate) → {save_path}")


if __name__ == "__main__":
    generate_dataset(15000, "synthetic_train.csv")
    generate_dataset(1500, "synthetic_test.csv")
    print("Done!")


