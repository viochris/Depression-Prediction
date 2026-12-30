# 🧠 Student Depression Predictor

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.55.0-FF4B4B?logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.3.3-150458?logo=pandas&logoColor=white)
![Model](https://img.shields.io/badge/Model-Logistic%20Regression-38a169)
![License](https://img.shields.io/badge/License-MIT-green)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://depression-prediction-form.streamlit.app/)

## 📌 Overview

**Student Depression Predictor** is a machine learning project that estimates the risk of depression in students from information about their studies, lifestyle, and mental health background. It consists of a Jupyter notebook that explores and cleans the data and compares several models, and a Streamlit web application in which a user fills in a student profile and receives a predicted status together with a probability. The two parts serve different readers. Someone who wants to try the idea can use the web app in a minute, while someone who wants to judge the quality of the work can read the notebook and check how every number on this page was obtained.

The final model is a **Logistic Regression** pipeline that includes its own preprocessing, so the application only has to collect the answers, drop the fields that the model does not use, and pass the rest to the saved pipeline. The result appears within the same page, with a green card for a lower estimated risk and a red card for a higher one. Because the same preparation steps travel with the model, a profile entered in the browser is encoded and scaled exactly as the training examples were, which avoids a common source of silent errors in deployed models.

🔗 **Try it live** at [depression-prediction-form.streamlit.app](https://depression-prediction-form.streamlit.app/). Nothing has to be installed. The demo runs on free hosting, so the first visit can take a while if the app has been asleep, and the form can be submitted as often as you like to see how different answers change the estimate. Use made up examples when you are only exploring, and avoid entering another real person's answers without their knowledge and permission.

> ⚠️ **This is not a medical diagnosis.** The project is made for learning and demonstration. It cannot replace an assessment by a psychologist or psychiatrist, and its result must not be used to label, exclude, or punish anyone. If you or someone you know has thoughts of suicide, please seek help now. In Indonesia, call **119** extension **8** or visit [healing119.id](https://healing119.id). In an immediate emergency, contact local emergency services.

> 📝 **About this version.** This is a fast-track assignment version of the project. The notebook keeps some trade-offs that are listed under Limitations, such as baseline modelling before cleaning. A cleaner version with a fuller end-to-end workflow is planned. It is kept public so that the whole workflow, including its weak points, can be read and checked. The list of those weak points appears in the Limitations section near the end of this page.

---

## ✨ Key Features

* 📝 **One page student profile.** All questions sit in a two column form on a single page, covering demographics, grades, daily habits, pressure, satisfaction, and mental health history. Every field has a help icon that explains its meaning and scale, so a first time user can fill it in without reading any documentation or creating an account. The whole page can be read from top to bottom before anything is entered, so there are no hidden steps.
* 🔮 **Instant risk estimate.** One button sends the profile to the saved pipeline and returns a predicted status with its probability. The preparation of the data happens inside the pipeline, which means that the user never has to encode, scale, or clean anything, and the same answers always produce the same result. No waiting for training is involved, because the model was prepared in advance in the notebook.
* 🎨 **Clear result card.** The outcome is shown in a coloured card with the status, the depression probability, and the confidence score. The colour gives a quick impression, while the two percentages show how close the case is to the boundary, which is important information that a label alone would hide from the reader. This helps a reader to separate a strong signal from a case that could easily have gone either way.
* 💚 **Help contacts when they matter.** Answering Yes to the question about suicidal thoughts adds a message that points to a support line and to emergency services. It appears whatever the model predicts, because a person who reports such thoughts deserves attention even if the estimated probability is low. The contact details are written directly on the page, so nothing else has to be opened to find them.
* 📓 **Documented analysis.** The repository includes the full notebook with charts, written observations, model comparison, feature selection, and tuning. Anyone can follow why a decision was made and can check the figures on this page against the saved outputs without running a single cell or downloading the data. It is written in English, with section titles that make a particular stage easy to find again later.

---

## 🎯 Context and Problem

Depression among students can affect concentration, attendance, relationships, and daily life. It is often hidden, because many students do not talk about how they feel, and counsellors cannot give the same amount of attention to everyone. Questionnaires and conversations remain the proper way to assess a person, but they take time. Academic deadlines, money worries, poor sleep, and isolation can build up over months, and by the time a change becomes obvious to other people, the student may already have been struggling for a long while.

A second difficulty is that a questionnaire or a spreadsheet of answers does not explain itself. Someone who collects such data still has to decide which answers matter, how they combine, and which students should be approached first. Doing this by intuition is slow and inconsistent, and it is easy to give too much weight to whatever was noticed last.

This project explores whether a model can learn which combinations of answers tend to appear together with depression in a survey dataset. Such a model could serve as an early signal that someone may benefit from a conversation. It cannot find the cause of a problem, and it cannot confirm that a person is or is not depressed. Keeping these two ideas apart matters, because a number produced by a model can easily look more certain than it really is, especially when the subject is someone's mental health. The estimate is meant to support human attention and not to direct it, since a student with a low score may still need help and a student with a high score may turn out to be coping well.

| Question | Does the project answer it? | How |
| :--- | :--- | :--- |
| Which factors appear most strongly with depression in this data? | Yes, for this dataset | Exploratory analysis and model coefficients |
| Can a profile be given a risk estimate quickly? | Yes | The form returns a probability after one click |
| Is this person clinically depressed? | No | Only a qualified professional can assess that |
| Why is this person struggling? | No | The model sees answers, not personal circumstances |
| Does it work for every student population? | Not established | The data describes students in India |

---

## 🤔 Why This Project Was Built
This project was built to practise a complete machine learning workflow on a subject that affects many students. A notebook alone shows the analysis, but only people who can read code are able to use it. Turning the chosen model into a web form lets anyone see how a trained model receives a profile and returns an estimate, which makes the work easier to demonstrate, question, and improve.

The subject was also a useful test of judgement. Predicting something as sensitive as depression shows why a good score is not enough on its own. The builder of such a tool has to think about which errors matter, how a result is worded, what a person should do after seeing it, and where the model should not be used at all. Those points are discussed openly on this page instead of being left out.

---

## 💡 What It Solves and Why

| Need | How far it is met | How the app does it | Why it works that way |
| :--- | :--- | :--- | :--- |
| Seeing which answers go together with depression | Met for this dataset | Charts in the notebook and model coefficients | The model was fitted on thousands of labelled records, so repeated patterns can be measured |
| Getting a quick first estimate | Met | A form and one button | The preprocessing and the model are saved together, so no manual preparation is needed |
| Using a model without programming | Met | A web page with labelled fields and help icons | Streamlit turns the Python functions into controls that run in a browser |
| Knowing where to turn after a worrying answer | Partly met | Help contacts appear when suicidal thoughts are answered with Yes | A contact is a next step, although it cannot replace a person who listens |
| Explaining one particular result | Not met | The app shows only the status and probability | No per-person explanation method is included |
| Diagnosing or treating depression | Not met | It is outside the purpose of the app | A diagnosis needs an interview and clinical judgement |

In short, the app lowers the effort needed to explore a risk estimate, and it helps to explain how such a model behaves. It does not remove the need for counsellors, friends, or family. Its most useful outcome is a conversation that might not have happened otherwise, and even that depends on how carefully the person using it treats the result.

---

## 🧭 Features in Detail

### 📝 Student Profile Form
The form is the only place where information enters the app. It gathers demographic details, grades, study and work hours, pressure and satisfaction scales, sleep, diet, financial stress, and two questions about mental health history. All answers are sent at the same moment when the button is pressed, so changing one field does not restart the calculation while you are still filling in the others.

### 🔮 Prediction Card
After submission, a card summarizes the outcome with a title, the predicted status, the probability of depression, and the confidence score. The colour follows the predicted class, red for Depressed and green for Not Depressed, so the outcome is visible at once. The numbers below it matter as much as the colour, because they show how close the case was to the boundary between the two classes.

### 💚 Help Message
When the answer about suicidal thoughts is Yes, a message appears under the card regardless of whether the prediction is red or green. It reminds the reader that the result is not a diagnosis, suggests talking to a counsellor or someone trusted, and gives the Indonesian support line together with advice for emergencies. It is deliberately tied to the answer and not to the model, because a model can be wrong.

### 📓 Analysis Notebook
The notebook is the record of how the model was made. It is divided into ten numbered sections, from loading the data to saving the final pipeline, and each stage has written observations next to its charts and scores. Reading it is the best way to understand why a column was cleaned, grouped, or removed, and why Logistic Regression was preferred over the other algorithms.

---

## 📖 How to Use the App

1. **Open the app** and fill in the profile. Answer every field according to the student's current situation, because each default is only an example and a forgotten field still takes part in the calculation. Take a moment over the scales, because some run from 0 to 5 while financial stress starts at 1 and job satisfaction ends at 4. It helps to read the question and the scale before changing a value, and to answer according to the recent situation of the student rather than a single unusually good or bad day.
2. **Press Predict Depression Status.** The values are sent to the model together, and the result card appears below the form. If suicidal thoughts were answered with Yes, a message with help contacts is shown under the card. The calculation takes only a moment, since the model is already loaded when the page opens and no other service has to be contacted. The calculation uses the saved model on the server, so the answer arrives quickly and nothing has to be trained again. Pressing the button once more after an edit replaces the previous card with a new one.
3. **Read the result carefully.** Treat it as a prompt for a conversation and not as a conclusion. You may change the answers and submit again to see how the estimate reacts, which is useful for understanding the model. A person who is struggling should be offered support even when the card is green, because a model can easily miss someone whose answers look ordinary. Comparing two profiles that differ in only one answer is a simple way to see how strongly the model reacts to that field, but it describes the model and not what would happen to a real person who changed that habit.

### 📝 Input Fields

| Field | Values | Used by the model |
| :--- | :--- | :---: |
| Gender | Male, Female | No |
| Age | 18 to 59 | Yes |
| Residential City Tier | Tier 1, Tier 2, Tier 3 | Yes |
| CGPA | 0.1 to 10.0 | Yes |
| Daily Sleep Duration | Less than 5 hours to More than 8 hours | Yes |
| Primary Occupation | Student, Working | Yes |
| Work Pressure | 0 to 5 | No |
| Academic Pressure | 0 to 5 | Yes |
| Study Satisfaction | 0 to 5 | Yes |
| Job Satisfaction | 0 to 4 | No |
| Dietary Habits | Healthy, Moderate, Unhealthy | Yes |
| Degree Program | High School, Bachelors, Masters, Doctorate | Yes |
| History of Suicidal Thoughts | No, Yes | Yes |
| Daily Work or Study Hours | 0 to 12 | Yes |
| Financial Stress | 1 to 5 | Yes |
| Family History of Mental Illness | No, Yes | Yes |

Gender, Work Pressure, and Job Satisfaction are still shown in the form, but they are removed before prediction, so changing them has no effect on the result. They were dropped because their coefficients were close to zero. They remain visible so that the form still matches the original columns of the dataset, and the help text of each one explains that it is excluded.

### 🔍 How to Read the Result
* **Predicted status** is Depressed when the estimated probability is above 50%, and Not Depressed otherwise. A value close to 50% means that the model is unsure, and the label alone would hide that uncertainty. The threshold is the standard one for this kind of classifier and was not adjusted for this project, so cases just below it deserve the same care. When the probability is near the middle, say between 40% and 60%, it is more honest to describe the case as uncertain than to repeat the label on its own.
* **Probability of Depression** is the model's estimate for the depressed class. It reflects patterns in the training data, so it should not be read as the exact chance that a particular person has depression. Small differences between two profiles, such as a few percentage points, are not meaningful enough to say that one student is at greater risk than another. The dataset contains a high share of depressed records, so probabilities learned from it may be higher or lower than what would be seen in a general student population.
* **Model Confidence Score** is the probability of the predicted class. For a Depressed result it equals the depression probability, and for a Not Depressed result it equals 100% minus that probability. It does not measure whether the model is correct. For this reason a very low depression probability appears together with a high confidence score, which is expected and not a contradiction between the two numbers. A high confidence on an unusual profile can still be wrong, because the model has no way of knowing that it has rarely seen such a combination of answers.

---

### 🧪 Example Profiles to Try
These examples were calculated with the saved model. Each starts from the default values of the form and changes only the listed answers, so you can reproduce them in the app and see how strongly the estimate reacts. They are invented profiles for demonstration only and do not describe any real student or any person in the dataset.

| Profile | Changes from the default values | Result | Probability of depression |
| :--- | :--- | :--- | :---: |
| Default example | None | Not Depressed | 14.24% |
| Calm and satisfied | Academic pressure 1, financial stress 1, healthy diet, study satisfaction 5 | Not Depressed | 0.69% |
| Heavy pressure | Academic pressure 5, financial stress 5, unhealthy diet, under 5 hours of sleep, 10 working hours | Depressed | 97.36% |
| One sensitive answer | History of suicidal thoughts set to Yes | Depressed | 66.86% |

The last row is the most important one to understand. A single answer moves the same profile from 14.24% to 66.86%, which shows how much the model depends on it. This is a property of the data and the model, and it is a reason to read every result together with the answers that produced it rather than relying on the label alone.

---

## 📷 Screenshots

### 🏠 Landing Page
![Home UI](assets/home_ui.png)  
*The page opens with a title, a short line about early detection of mental health risks, and a box that explains what the model does. It states that a Logistic Regression model estimates the probability of depression from the student's profile. The input form sits directly below this header on the same page, so there is no menu to learn and no account to create before trying a prediction. A reader therefore understands the purpose and the kind of model being used before entering any information.*

### 📝 Student Profile Form
![Input Form](assets/input_form.png)  
*The form is arranged in two columns and starts with example values, which should be replaced with the real answers. Each field has a small help icon that explains the scale, and nothing is calculated until the button at the bottom is pressed. The left column mostly covers demographics, grades, sleep, and pressure, while the right column covers satisfaction, diet, degree, mental health history, working hours, and financial stress. The example values are only placeholders for a quick demonstration. Mental health history questions are set to No until the person chooses otherwise, so that no sensitive answer is assumed on their behalf.*

### ✅ Prediction Result
![Prediction Result](assets/prediction_output.png)  
*With the default example values, the model predicts Not Depressed with a depression probability of 14.24%. The card also shows the confidence score, which is the probability of whichever class was predicted. This screen shows the outcome of the untouched example profile. It is an illustration of the layout and says nothing about any real student. The green colour and the status appear together with both percentages, so a reader can see not only which class was chosen but also how far the case is from the point where the label would change.*

### 📊 Feature Importance
![Feature Importance](assets/feature_importances.png)  
*This chart comes from the notebook and shows the absolute Logistic Regression coefficients before feature selection. It is not displayed inside the web app. A longer bar means a larger weight in the model, not that the factor causes depression. Suicidal thoughts stand far above the other inputs, followed by occupation and academic pressure, while gender and work pressure sit at zero. It helps to explain why some fields were removed, since gender and work pressure show no weight at all, while the answer about suicidal thoughts clearly stands apart from every other input in the list.*

---

## 🔬 Data and Method

### 🗂️ Dataset
The raw file, `Bengkod-Depresi.csv`, has 28,008 rows and 18 columns. It covers age, city, degree, grades, pressure and satisfaction scales, sleep, diet, financial stress, and two questions about mental health history. After cleaning, 27,876 rows remain. About 58.5% of the records are labelled as depressed, so no oversampling was applied. The dataset is not included in this repository because it was provided for a university assignment and contains sensitive mental health survey responses. The two classes are unequal but both well represented, and accuracy is therefore read together with recall, precision, and F1 throughout the analysis instead of being used alone.

### 🧹 Cleaning and Feature Engineering
Duplicated rows were removed, missing values in Financial Stress were filled with the median, and rows without a target value were dropped. Invalid city names and typing errors were corrected or removed, and the cities were grouped into two tiers. Degrees were grouped into education levels, rare or unclear categories were removed, rows with a CGPA of 0 were discarded, and every occupation other than Student became Working. Grouping reduces the number of categories with very few examples, which would otherwise give the model weights that depend on a handful of students and change easily with a different split.

### ⚙️ Preprocessing
The cleaned data was split into 80% training and 20% testing with stratification. A `ColumnTransformer` applies one-hot encoding to sleep duration and diet, ordinal encoding to the other categorical fields, and standard scaling to numerical fields. It is fitted on the training part only and saved inside the same pipeline as the model. Scaling puts numbers such as age and grades on a comparable range, which matters for a linear model with regularization and for distance based methods, while the tree based models are hardly affected by it.

### 🥊 Model Comparison

| Model | Accuracy | Recall | Precision | F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **84.19%** | **89%** | **85%** | **87%** |
| Random Forest | 83.85% | 88% | 85% | 86% |
| XGBoost | 83.52% | 88% | 85% | 86% |
| Naive Bayes | 81.65% | 87% | 82% | 85% |
| K-Nearest Neighbors | 81.19% | 87% | 82% | 84% |

Logistic Regression had the highest accuracy and recall after preprocessing. Recall was given priority, because missing a student who is depressed is usually more serious than raising a concern that turns out to be unnecessary. The differences between the top three models are small, so this choice also favours the simplicity and interpretability of a linear model. A false alarm can still cause worry or stigma, so precision was reported as well, and a real programme would need to decide how to follow up on a warning with care and privacy.

### 🏁 Final Model
Removing Gender, Work Pressure, and Job Satisfaction left 13 features and practically unchanged scores. The deployed model has **84.20% accuracy, 89% recall, 85% precision, and 87% F1** on the test set. A grid search reached 84.22% accuracy, and the simpler untuned model was kept because the difference was negligible. A recall of 89% also means that about one in ten depressed students in the test data was not detected. These scores come from a test set drawn from the same source as the training data, so they describe how well the model generalizes within this dataset and not how it would perform somewhere else.

### 📊 What the Model Relies On
Before feature selection, the largest coefficients belonged to suicidal thoughts (2.495), occupation (1.706), academic pressure (1.161), an unhealthy diet (1.059), and financial stress (0.792). The occupation weight should be treated with caution, since only 31 records belong to the Working group. A coefficient describes how the model uses a column after preprocessing, and its size does not prove that changing that factor would change how a person feels. Academic pressure and financial stress rise with the estimated risk, which matches common experience, yet the data was collected at one point in time and cannot show which of these came first.

```mermaid
flowchart TD
    A["Survey data"] --> B["Cleaning and feature engineering"]
    B --> C["Train and test split"]
    C --> D["Preprocessing and five models"]
    D --> E["Feature selection and tuning"]
    E --> F["best_model.joblib"]
    F --> G["Streamlit form and prediction"]
```

---

## ⚙️ How the App Works

1. **Load the model once.** When the app starts, it reads `best_model.joblib` and keeps it in memory, so later predictions do not load the file again. If the file is missing or damaged, an error message explains the problem and the app stops instead of showing a form that cannot work. This also means that every visitor of the same running app shares one loaded model.
2. **Collect the answers.** The form gathers sixteen values and holds them until the button is pressed. Because they are sent together, you can move between fields freely and correct earlier answers without triggering a calculation after each change, which keeps the page quiet while you are still thinking. Nothing is saved while you type.
3. **Build one row of data.** The answers are placed in a table with the same column names as the training data, and the three fields that the model does not use are removed. The column names must match exactly, since the saved pipeline selects each input by its name. Keeping this step in its own function makes the interface code easier to read and change.
4. **Predict and display.** The pipeline encodes and scales the row, and Logistic Regression returns the probability of each class. The app shows the class with the higher probability, formats both percentages, and adds the help message when the related answer is Yes. No new learning happens at this point, since the model only applies what it learned during training.

### 🏷️ Meaning of the Main Choices
* **City tier** groups Indian cities. Tier 1 stands for the large metropolitan cities used in the notebook, such as Mumbai, Delhi, Bangalore, and Chennai, while Tier 2 covers the other cities in the data. Tier 3 has no training examples and is offered only as a placeholder for future data. Choose the tier that matches the kind of city where the student currently lives.
* **Dietary habits, sleep, and degree** use the same categories as the cleaned dataset. Sleep is chosen from four ranges, diet from Healthy, Moderate, or Unhealthy, and the degree from High School to Doctorate, so answers that fall between two options should be rounded to the closest honest description. Picking the nearest category is better than guessing a more favourable or less favourable one.
* **The scales** run from low to high. A larger number means more pressure, more satisfaction, or more financial stress, depending on the question. There is no correct answer, and two people may rate a similar situation differently, which is one more reason to treat small differences in the result with care.

---

## 🧩 Tech Stack

| Part | Tool | Role |
| :--- | :--- | :--- |
| **Web app** | Streamlit | Form, result card, and help message |
| **Model** | Scikit-learn and imbalanced-learn pipeline | Preprocessing and Logistic Regression |
| **Data handling** | Pandas and NumPy | Building the input row and cleaning data |
| **Model file** | Joblib | Saving and loading the pipeline |
| **Notebook** | Matplotlib, Seaborn, XGBoost | Charts and model comparison |

The application does not call any external AI service, database, or school system, and it needs no API key. The model file is stored in the repository and loaded once when the app starts. The answers typed into the form are used to calculate the result and are not written to a file or database by this code, although the online demo does process them on the hosting server. This keeps the project simple to host and to understand, but it also means that there is no history of earlier results, no account, and no connection to a counselling service beyond the contacts shown on screen.

---

## 🔌 Integrations and What You Need

| Service or tool | Used for | Needed from you |
| :--- | :--- | :--- |
| **Streamlit Community Cloud** | Hosting the public demo | Nothing to use the demo |
| **GitHub** | Storing the code, model, and notebook | Git only if you want your own copy |
| **Google Colab** | The environment the notebook was written in | Only to run the notebook again |

Beyond these, there is no link to a school system, health record, or messaging service. The app does not send notifications and does not keep a history, so nobody is informed automatically when a result is high. Any follow up depends entirely on the person who is reading the screen. This limited scope is intentional, since the project is a demonstration and not a case management system.

**What you need** depends on your goal. To try the app, a browser and an internet connection are enough. To run it on your own computer, you need Python and the listed libraries. To repeat the training, you additionally need the dataset, which is not shared here, together with the plotting and boosting libraries used in the notebook.

---

## 💻 Installation

**To use the live demo** you only need a browser. **To run it yourself** you need Python 3.11 or newer (3.12 is recommended) and Git. The pinned version of NumPy does not install on older Python versions. The first option is enough to explore the behaviour of the model, while the second is useful if you want to read or modify the code and test it on your own computer. A local copy behaves like the online one, and it has the advantage that the answers you type are processed only on your own computer instead of on a hosting server.

```bash
git clone https://github.com/viochris/Depression-Prediction.git
cd Depression-Prediction

python -m venv venv
# Windows
.\venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Run the command from the project folder, because the model is loaded with a relative path. The app then opens at `http://localhost:8501`. If the command is started from a different folder, the app stops with a message that the model file cannot be found, so change into the project folder first. Stop the app with `Ctrl+C` in the terminal when you have finished. If the port is already in use, Streamlit picks another one and prints the correct address for you to open.

**The notebook** can be read directly on GitHub with all of its outputs. Running it again also requires the dataset, Jupyter, Matplotlib, Seaborn, and XGBoost, which are not listed in `requirements.txt`. It was written for Google Colab and reads the data from `/content/Bengkod-Depresi.csv`. Because the outputs are saved inside the notebook file, the charts, tables, and scores stay visible even without the data or any installation. Because the dataset is not shared here, treat the saved outputs as the record of the original run, and avoid clearing them unless you have the data and intend to run every cell again.

---

## 📁 Project Structure

```text
├── app.py                                          # Form, result card, help message
├── function.py                                     # Model loading and prediction
├── requirements.txt                                # App dependencies
├── Depression-Prediction-Model/best_model.joblib   # Trained pipeline
├── FAST_TRACK_Prediksi_Depresi_Bengkod_Final.ipynb # Analysis and training
├── assets/                                         # Screenshots and charts
├── LICENSE                                         # MIT License
└── README.md
```

---

## 💪 Strengths
* **Complete workflow.** The repository shows the path from raw data to a working web app, including exploration, cleaning, comparison of five algorithms, feature selection, and tuning, so a reader can follow how the final model was chosen. The notebook also records the decisions taken along the way, with section titles and short explanations next to the code and its results. The intermediate results are kept as well, including the weaker baseline, which shows what each later step contributed and not only the final score.
* **Interpretable model.** Logistic Regression assigns one weight to each input, which makes it easier to discuss what drives a prediction than with a large ensemble, especially in a sensitive subject where unexplained answers are difficult to trust. The coefficient chart gives a starting point for questions about the model, even though it cannot explain every individual case on its own. The weights can be listed and compared, which gives teachers, reviewers, and other students something concrete to question.
* **Self-contained and light.** Preprocessing and model travel together in one small file. The app starts without any external service, which also means that the same input is always processed in the same way. There are no keys to configure and no quota that can run out, so the demo behaves the same for the first visitor and the hundredth. Hosting is inexpensive for the same reason, and the project can be shared or presented without setting up any account for the model itself.

---

## ⚠️ Limitations
* **Heavy reliance on one question.** Suicidal thoughts carry by far the largest weight. A student who does not answer honestly, or does not want to answer, can receive a very different estimate. The question is also sensitive and should only be asked with care and consent. A real deployment would have to test how much performance is lost without this question and decide whether asking it is appropriate at all. This also means that the model may mostly repeat what that single answer already tells a human, while adding much less for students who answer No.
* **One population.** The data uses Indian cities and reflects that context. The model has not been validated on students in Indonesia or elsewhere, so its probabilities may not be meaningful there without new data and testing. Differences in education systems, daily habits, language, and willingness to talk about mental health could all change how well the patterns apply. Using it outside that context without new evidence could produce confident results that are systematically wrong for a whole group of students.
* **Tier 3 was never learned.** The training data was grouped into Tier 1 and Tier 2 only. Tier 3 is offered in the form for future data, and a result produced with it has no support from the training examples. The same applies to unusual combinations of answers that rarely or never appear in the data, where the model can only extend patterns it saw elsewhere. The form accepts it without an error, which is exactly why it has to be mentioned here, since a normal looking result can hide that the input was never seen.
* **Very few working students.** Only 31 records are in the Working group, so predictions for working students are much less reliable than those for full-time students, even though the model gives this field a large weight. A larger and more balanced sample of students who also work would be needed before anything useful could be said about that group. Removing the field or collecting far more examples would both be reasonable choices for a later version, and each should be compared on test data.
* **Workflow trade-offs.** The first exploration and the baseline models used data that was not yet cleaned, and some missing values were filled before the train and test split. The comparison between the baseline and the final models is therefore not perfectly fair. A future version should fit every preparation step on the training data only and repeat the baseline on cleaned inputs, so that the gain can be measured properly. The reported final scores come from a test set that the final model did not train on, but they should still be read as estimates from an assignment project and not as a certified benchmark.
* **No individual explanation.** The app shows a status and a probability, but it does not say which answers pushed this particular result up or down. Adding one would help a counsellor to see whether an estimate rests mainly on a single answer or on several answers together. Two students can receive similar probabilities for very different reasons, and the person who follows up has to discover those reasons by talking with them.

---

## 🛠️ Troubleshooting

| What you see | Likely cause | What to do |
| :--- | :--- | :--- |
| *Model file not found* | The app was started outside the project folder, or the model file is missing | Change into the project folder and check `Depression-Prediction-Model` |
| *Model file is corrupted or incomplete* | The file was not downloaded completely | Clone or download the repository again |
| An unexpected error while loading the model | Library versions differ from the ones used to save it | Install the versions in `requirements.txt` in a fresh environment |
| Installation of NumPy fails | The Python version is older than 3.11 | Create the environment with Python 3.12 |
| The result barely changes | The edited field is one that the model ignores, or has a small weight | See the list of input fields to check which ones are used |
| The online demo takes long to open | The app was asleep on free hosting | Wait for it to start, then reload the page if needed |

---

## ✅ Conclusion
The project shows that a simple and interpretable model can separate the two classes of this dataset reasonably well, and that preprocessing, especially scaling, matters a great deal for Logistic Regression and K-Nearest Neighbors. It works as a demonstration of an end-to-end machine learning workflow. It is not ready to make decisions about real students, and any practical use would need local data, ethical review, and the involvement of mental health professionals. The most valuable lessons are about the process. Cleaning decisions, the choice of metric, and the honest description of limits shape the usefulness of a model at least as much as the algorithm that is selected.

---

## 💡 Suggestions

**For users.** Use the result as a reason to check in with someone, never as proof. Ask for consent before entering another person's answers, keep the result private, and offer help regardless of the label if the person is clearly struggling. Choose a private and calm moment, explain why you are asking, and let the person decide whether to answer the sensitive questions. If the situation sounds urgent, do not wait for any tool. Stay with the person, contact a professional or an emergency service, and involve someone they trust.

**For future development.**
* Rebuild the workflow so that cleaning and imputation are fitted only on training data, then repeat the comparison. Keeping every preparation step inside one pipeline would make this much easier to verify, and it would show whether the current scores were helped by information that should not have been available. The new scores should then be reported next to the old ones so that readers can see the difference.
* Test how well the model works without the question about suicidal thoughts, and report the difference honestly. This would show how much the other answers contribute on their own, and whether a gentler form that avoids the most sensitive question could still be useful as a first signal. The comparison should pay special attention to recall, since that is the measure this project values most.
* Check the probabilities with a calibration curve and examine results for different groups of students. A probability is only helpful when cases given 70% turn out to be positive about seven times in ten, and that should hold for younger, older, working, and full-time students alike. The results for each group should be published, including any group where the model performs clearly worse.
* Show the main factors behind each prediction, and collect local data before any use outside the original context. Data gathering would need informed consent, secure storage, and review by people who understand research ethics, because mental health answers are highly personal information. These explanations should be worded carefully, so that a student is never told that one habit is the cause.

---
## 📄 License
This project is licensed under the **MIT License**, which allows you to use, copy, modify, and share the code as long as the copyright notice and the license text are kept with it. The software is provided without any warranty. See the [LICENSE](LICENSE) file for the full terms. The license covers the code in this repository, and it does not turn the predictions into medical advice or grant any rights to the dataset, which is not included here.

---
**Author** [Silvio Christian Joe](https://github.com/viochris)

*"The true measure of a system's intelligence is its ability to foster well-being."*
