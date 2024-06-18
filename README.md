# Statistisches Lernen 2 - Workshop

video: https://www.youtube.com/watch?v=HGwBXDKFk9I
## Topic: Computer Vision for soil type image classification
### Workshop-Team:
- Granitzer Andreas
- Gula Dominik
- Huber Harald
- Tollinger Alexander
- Werlberger Christian

![Soil image](./_static/soil_types.png)

Source: Machine Learning for Engineers ([Link](https://apmonitor.com/pds/index.php/Main/SoilClassification)) 

## Grundlagen des Labs
### Motivation
Der vorliegende Workshop untergliedert sich in 3 Module und befasst sich mit der **automatisierten Klassifizierung von Bodenproben** auf Basis von maschinellem Lernen (ML). Die Aufgabe besteht vereinfacht darin, bildhafte Aufnahmen von Bodenproben automatisiert in 3 Klassen (a - Gravel = Kies, b - Sand und d - Silt = Schluff) einzuteilen, welche sich hinsichtlich ihrer Korngrößenbereiche unterscheiden. Vergleichbare Aufgabenstellungen treten häufig in der Planungsphase von (komplexen) Bauvorhaben auf, wobei die Klassifizierung entnommener Bodenproben zumeist visuell durch geologisches Fachpersonal erfolgt. 

![Baggerschurf](./_static/schurf.jpg)

Source: bodengutachter.at ([Link](https://bodengutachter.at)) 

In der Praxis ist die "Ansprache" von Bodenproben oftmals mit einem **hohen Zeitaufwand** verbunden bzw. unterlieget einer (ungewollten) **subjektiven Schwankungsbreite** in Abhängigkeit des ausführenden Fachpersonals ("Frage drei Geologen nach ihrer Meinung, und du bekommst vier Antworten."). Die vorliegende Aufgabstellung besitzt daher eine hohe Relevanz in Hinblick auf eine effiziente und sichere Durchführung von Bauvorhaben und stellt gleichzeitig ein aktives Forschungsgebiet dar (vgl. [Pandiri et al., 2024](./_literature/2024%20-%20Pandiri%20et%20al.pdf), [Katinah, 2024](./_literature/2024%20-%20Katinah.pdf)). 

![Publikation](./_static/science_relevance.png)

Source: ScienceDirect ([Link](https://www.sciencedirect.com/science/article/pii/S0957417423026878)) 

Zur Bearbeitung der beschriebenen Aufgabenstellung wurden im Zuge dieses Labs drei ML-gestützte Vorgehensweisen entwickelt, welche auf folgende theoretische Grundlagen der LVs "Statistisches Lernen I", "Statistisches Lernen II" bzw. "Machine Learning and Deep Learning" aufbauen:
- kMeans Clustering
- Convolutional Neural Networks (CNN)
- Transfer Learning
- Data Augmentation
- Multilabel Classification using SoftMax activation function

> Falls es bei einem dieser Keywords Aufholbedarf gibt, könnt ihr dies im Vorfeld der Präsenzeinheit am 21.6.2024 im Rahmen von Modul 1 auffrischen. Zudem sind alle zugrundegelegten Referenzen direkt verlinkt bzw. können via [Literatur](./_literature/) heruntergeladen werden.

---

### Ablaufbeschreibung des Workshops
Der Workshop gliedert sich in folgende drei Module:
- Modul 1: Vorbereitung, Theorie und Lab 01 (optionale Auffrischung **vor** Präsenzeinheit am 21.6.2024)
- Modul 2: Lab 02 (Präsenzeinheit am 21.6.2024)
- Modul 3: Lab 03 (optionale Vertiefung **nach** Präsenzeinheit am 21.6.2024).

Die einzelnen Module beinhalten jeweils ein Do-It Lab in Form eines Jupyter-Notebooks. Jedes Notebook beinhaltet jeweils eine Lösungsvariante zur automatisierten Klassifizierung von Bodenproben auf Basis von Maschinellem Lernen, wobei der Schwierigkeitsgrad von Modul 1 => Modul 3 ansteigt. Zusätzlich sind einzelne Aufgabenstellungen integriert, welche eigenständig zu lösen bzw. beantworten sind. Die **vermittelten Lernziele** sind jeweils am Beginn des Notebooks aufgelistet.

---

### Datengrundlage
Die Datenbasis für diesen Workshop bilden 90 klassifizierte Bodenaufnahmen, welche [Machine Learning for Engineers](https://apmonitor.com/pds/uploads/Main/soil_photos.zip) entnommen worden sind. Sie umfasst jeweils 30 Fotos mit dem Label "Gravel", "Sand" and "Silt".

## Modul 1: Vorbereitung & Theorie (vor Präsenzeinheit am 21.6.2024)

![Recap](./_static/recap.jpg)

Source: Adobe Stock ([Link](https://stock.adobe.com/de/search?k=recap)) 

### Theoretical basics

Nachfolgend werden die **theoretischen Grundlagen in kompakter Form** aufgefrischt. Dafür wurden ausschließlich seriöse und nachvollziehbare Referenzen herangezogen (kein ChatGPT), welche im Ordner [Literatur](./_literature/) nachgeschlagen werden können. Da die Literatur zum Teil in Englisch vorliegt, sind einzelne Textbausteine auch in Englisch übernommen worden.

#### **kMeans Clustering**

kMeans stellt ein (unsupervised) ML-Verfahren zur Clusteranalyse von n-dimensionalen Datenpunkten dar, welches aus drei wesentlichen Schritten besteht:
1. Initialisierung: Wähle zufällig k Anfangszentren.
2. Zuordnung: Ordne jeden Datenpunkt dem nächstgelegenen Clusterzentrum zu.
3. Aktualisierung: Berechne die neuen Clusterzentroiden als Mittelwerte der zugeordneten Datenpunkte.

Diese Schritte führen zu einer Gruppierung der Datenpunkte in k Cluster, wobei jeder Punkt dem Cluster zugeordnet ist, dessen Zentrum am nächsten liegt. Der kMeans-Algorithmus ist einfach und effizient, kann jedoch lokale Minima erreichen und ist sensitiv gegenüber der Initialisierung der Zentroiden. Nachfolgend wird die iterative Vorgehensweise zur kMeans-Clusteranalyse für einen 2-dimensionalen Parameterraum illustriert:

![kMeans](./_static/kmeans.png)

Source: [Géron (2022), p. 266](./_literature/2022%20-%20Geron.pdf)

> In Lab 01 wird kMeans zum Clustern ähnlicher Bodenaufnahmen verwendet. Die Zuordnung zu den Klassen "Kies", "Sand" und "Schluff" erfolgt **semi-supervised**, d.h., Bildaufnahmen im Nahbereich der ermittelten 3 Cluster-Zentroide werden nach Abschluss der Cluster-Analyse manuell (von uns als human Experts) klassifiziert, und im nächsten Schritt allen Bildaufnahmen innerhalb der jeweiligen Cluster zugeordnet. 

---

#### **Convolutional Neural Networks (CNN)**

CNNs stellen eine Sonderform von neuronalen Netzwerken dar, welche vor allem für Klassifikationsaufgaben im Bereich Bild- und Spracherkennung bzw. NLP zur Anwendung kommen. CNN-Architekturen umfassen in der Regel einen Input Layer, alternierende Abfolgen von Convolutional (Conv2D) & Pooling Layern (MaxPool) sowie einen Flatten Flayer, welcher den Input Layer eines konventionellen (fully-connected) Deep Neural Networks darstellt; vgl. [Polo Club, 2024](https://poloclub.github.io/cnn-explainer/):

![CNN architecture](./_static/cnn-architecture.png)

Source: Michael Kohlegger (2023)

CNNs zeichnen sich im Vergleich zu konventionellen (fully-connected) Deep Neural Networks bei der Bilderkennung vor allem durch folgende Eigenschaften aus:
- Reduktion der zu lernenden Parameter (Weights, Biases) und Inputs (Pixel)
- Erkennung von (räumlichen) Korrelationen in komplexen Bildern
- Robust gegenüber geringfügigen Verschiebungen / Rotationen der Pixel im Bild

> Warum das so ist, beantwortet Josh Starmer von StatQuest in diesem großartigen 15 min Video: [Image Classification with Convolutional Neural Networks](https://www.youtube.com/watch?v=HGwBXDKFk9I). Zusätzlich werden die grundlegenden Rechenoperationen des folgenden CNN anschaulich dokumentiert:

![CNN-operations](./_static/cnn-operations.png)

Source: Josh Starmer (2021)

> [Polo Club, 2024](https://poloclub.github.io/cnn-explainer/) liefert ergänzend einen interaktiven CNN Explainer, mit welchem ihr den Aufbau der einzelnen CNN-Bausteine pro-aktiv untersuchen könnt. Lies dir den zugrundeliegenden Blogbeitrag durch und beantworte folgende Fragen:

1. Wie ist ein Layer eines CNN aufgebaut?

*< your response >*

2. Was stellt der Input Layer dar? Macht es einen Unterschied, ob RBG oder grayscale Bilder verarbeitet werden?

*< your response >*

3. Was ist eine Feature Map und welche Hyperparameter liegen dieser zugrunde?

*< your response >*

4. Welche Funktion haben Pooling Layer?

*< your response >*

5. Warum reduziert sich bei Anwendung eines CNN die Anzahl der Inputs im Flatten Layer im Vergleich zu einem konventionellen (fully-connected) Deep Neural Network?

*< your response >*

6. Welche Funktion hat der Flatten Layer?

*< your response >*

> Falls du weiter in die CNN-Welt eintauchen willst, haben wir zwei weitere Referenzen bereitgestellt: [Trask (2019), p. 177-185](./_literature/2019%20-%20Trask.pdf) and/or [Géron (2022), p. 479-536](./_literature/2022%20-%20Geron.pdf). In den Modulen 2-3 kommen CNNs zur Image Classification zum Einsatz.

---

#### **Transfer Learning**

Transferring knowledge from one task to another is called transfer
learning, and it’s one of the most important techniques in machine
learning today, especially when using deep neural networks (i.e.,
neural networks composed of many layers of neurons). 

It is generally not a good idea to train a very large DNN from scratch without first
trying to find an existing neural network that accomplishes a similar task to the one
you are trying to tackle. If you find such as neural network, then you can 
generally **reuse most of its layers**, except for the top ones. This technique is 
called **transfer learning**. It will not only **speed up training**
considerably, but also requires **significantly less training data**; vgl.  [Géron (2022), p. 373](./_literature/2022%20-%20Geron.pdf).

> In Lab 03 wird das CNN-Modell [VGG16](https://www.geeksforgeeks.org/vgg-16-cnn-model/)
> als Grundlage für die automatisierten Klassifizierung von Bodenproben herangezogen.

---

#### **Data augmentation**

Data augmentation artificially **increases the size of the training set** by generating
many realistic variants of each training instance. This reduces overfitting, making this
a regularization technique. The generated instances should be as realistic as possible:
ideally, given an image from the augmented training set, a human should not be able
to tell whether it was augmented or not. For example, you can **slightly shift,**
**rotate, and resize every picture in the training set by various amounts** and add 
the resulting pictures to the training set. In general, you can also
**flip the pictures horizontally** (except for text, and other asymmetrical objects). By
combining these transformations, you can greatly increase your training set size.
This forces the model to be more tolerant to variations in the position, orientation,
and size of the objects in the pictures; vgl. [Géron, 2022, p. 500](./_literature/2022%20-%20Geron.pdf). 

> In Lab 02, data augmentation is used to increase the size of the training set and enhance the performance of a CNN classifier.

![Data augmentation](./_static/dataaugmentation.png)

Source: [Géron, 2022, p. 500](./_literature/2022%20-%20Geron.pdf)

---

#### Multilabel Classification using SoftMax activation function

With reference to our scenario, each image can have a percentage (probability) 
associated with each class ("Kies", "Sand", and "Schluff"). This differs from traditional 
single-label classification, where each instance is assigned exactly one label.
This classification technique is referred to as "Multilabel Classification";
compare [Géron, 2022, p. 125-127](./_literature/2022%20-%20Geron.pdf).

In multilabel classification, the **softmax activation layer** is commonly used in 
the output layer of a neural network to provide a probability distribution over multiple (#K) classes.
The softmax function takes a vector of raw scores $z_i$ (logits) from the final layer 
of the neural network and transforms them into a probability distribution.
The output probabilities are normalized such that they sum to 100% (or 1.0), 
indicating the likelihood of each class being the correct label.

![softmax](./_static/softmax.jpg)

Source: [Sadoon, 2021](./_literature/2021%20-%20Sadoon.pdf)

> In Lab 02, multilabel classification in combination with the SoftMax activation
> function will be used to identify the purity of the classes in different soil images. 

### Lab 01: Clustering for Semi-Supervised Learning

> Nun solltet ihr ein ausreichendes Rüstzeug für die hands-on Exercises dieses
> Workshops haben. Zum Aufwärmen wird im [ersten Notebook](./module_1_semi-supervised_learning/kmeans.ipynb) die automatisierte
> Klassifizierung von Bodenproben mittels Clustering for Semi-Supvervised Learning
> untersucht, d.h., die Bildaufnahmen werden zunächst mittels kMeans in 3 Cluster 
> eingeteilt, welche im nächsten Schritt auf Basis einer visuellen Prüfung den Klassen
> "Kies", "Sand" und "Schluff" zugeordnet werden; siehe auch 
> [Géron (2022), p. 275-278](./_literature/2022%20-%20Geron.pdf).

## Modul 2: Präsenzeinheit (in-class am 21.6.2024)

### Lab 02: Klassifizierung mittels CNNs built from scratch

Auf Basis der in Modul 1 vermittelten theoretischen Grundlagen bzw. Beschreibung
der Aufgabenstellung erstellen wir nun im [zweiten Notebook](./module_2_cnn_from_scratch/1_cnn_tasks.ipynb) eine CNN-Architektur "from scratch". Im Wesentlichen werden wir unter Verwendung der **PyTorch** Library 
- eine CNN-Architektur entwerfen,
- Trainingsparameter festlegen (Optimierungsalgorithmus, batch size for mini-batch gradient descent; vgl. [Géron (2022), p. 148-149](./_literature/2022%20-%20Geron.pdf), # epochs) und die 
- Performance des Modells untersuchen. 

> Als Highlight wird das trainierte Modell sowohl für eine single-label Classification 
> als auch die multi-label Classification verwendet; vgl. Modul 1.

Im Nachgang soll erörtert werden, auf welche Weise die Modell-Performance weiter 
erhöht werden könnte bzw. welche besonderen Herausforderungen die Klassifizierung
von Bodenaufnahmen mit sich bringt.

## Modul 3: Vertiefung (nach Präsenzeinheit am 21.6.2024)

### Lab 03: Klassifizierung mittels CNNs built from pre-trained models

Für die besonders Schnellen bzw. Motivierten unter euch haben wir in Modul 3
ein [weiteres Notebook](./module_3_cnn_pre-trained/clustering_visual_transfer_learning_vgg16.ipynb) vorbereitet, in welchem wir uns die Magie des "Transfer Learnings"
zunutze machen. Im Unterschied zu Lab 02 bauen wir unsere CNN-Architektur auf
dem vortrainierten VGG-16-Modell mit CNN-Architektur auf. Im Wesentlichen werden 
wir unter Verwendung der **PyTorch** Library 
- das VGG-16-Modell auf unsere Aufgabenstellung anpassen,
- den Trainingsdatensatz mittels Data Augmentation erweitern und die
- Performance des Modells untersuchen. 

Im Nachgang soll die Performance dieses Modells mit jenem aus Lab 02 (CNN built from scratch) verglichen werden.
