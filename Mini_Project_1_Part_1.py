import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import pickle

#Load Minst Files
mnist_data = loadmat(r"C:\Users\brand\OneDrive\Desktop\Pycharm Data\Mini_Project_1_minst_data\mnist.mat")

#Load the test vectors and Convert the data to doubles
testY = mnist_data['testY']
testY = testY.transpose()

testX = mnist_data['testX']
testX_norm = testX.astype(np.float64)/255

trainY = mnist_data['trainY']
trainY = trainY.transpose()

trainX = mnist_data['trainX']
trainX_norm = trainX.astype(np.float64)/255

#Task #1 Code--------------------------------------------------
def Beta_and_alpha_Vals_One_Versus_All(trainY, trainX_norm, k):

    # Create a column of ones with the same number of rows for trainX
    n_rows = trainX_norm.shape[0]
    ones_column = np.ones((n_rows, 1))

    #add the ones vector to trainX
    trainX_appended = np.hstack((trainX_norm, ones_column))

    #Create my trainY labels
    trainY_signs = np.where(trainY[:, 0] == k, 1, -1).reshape(-1, 1)

    #This Equation finds my embedding vector via QR factorization
    Q, R = np.linalg.qr(trainX_appended)
    Q_T = Q.transpose()
    R_pinv = np.linalg.pinv(R)
    One_Versus_All_Theta =  R_pinv @ Q_T @ trainY_signs

    # Break down the Theta vector in terms of alpha and beta vectors to return
    Beta = One_Versus_All_Theta[:-1]
    alpha = One_Versus_All_Theta[-1, 0]

    # return beta then alpha
    return Beta, alpha
def Beta_and_alpha_Vals_One_Versus_One(trainY, trainX_norm, i, j):

    # 1) Create mask for classes i or j
    mask_ij = (trainY[:, 0] == i) | (trainY[:, 0] == j)

    # 2) Subset features & labels
    X_sub = trainX_norm[mask_ij]  # shape (N_ij, d)
    Y_sub = trainY[mask_ij]  # shape (N_ij, 1)

    # 3) Build ±1 labels vector
    trainY_labels = np.where(Y_sub[:, 0] == i, 1, -1).reshape(-1, 1)

    # 4) Append bias column
    trainX_appended = np.hstack([X_sub, np.ones((X_sub.shape[0], 1))])

    # 5) QR solve exactly as before
    Q, R = np.linalg.qr(trainX_appended)
    Q_T = Q.transpose()
    R_pinv = np.linalg.pinv(R)
    One_Versus_One_Theta = R_pinv @ Q_T @ trainY_labels

    Beta = One_Versus_One_Theta[:-1]
    alpha = One_Versus_One_Theta[-1, 0]

    # return beta then alpha
    return Beta, alpha

#Pickle the necessary vectors
# Load all vectors from the pickle file
def save_all_weights():
    # Save Alpha and beta vectors for One Versus All Classifiers
    with open("weights.pkl", "wb") as file:
        # One-versus-All
        for i in range(10):
            Beta, alpha = Beta_and_alpha_Vals_One_Versus_All(trainY, trainX_norm, i)
            pickle.dump({f"Beta_{i}": Beta}, file)
            pickle.dump({f"alpha_{i}": alpha}, file)

        # One-versus-One
        for i in range(9):
            for j in range(i+1, 10):
                Beta, alpha = Beta_and_alpha_Vals_One_Versus_One(trainY, trainX_norm, i, j)
                pickle.dump({f"Beta_{i},{j}": Beta}, file)
                pickle.dump({f"alpha_{i},{j}": alpha}, file)
def load_all_weights():

    weights = {}
    with open("weights.pkl", "rb") as file:
        while True:
            try:
                # Load each {name: vector} pair
                data = pickle.load(file)
                weights.update(data)  # Add the loaded pair to the dictionary
            except EOFError:
                break  # End of file reached
    return weights

# These Functions return a label vector that guessess the written digits, 1 means that the digit is equal to k, -1 means the digit is not equal to k
def testY_comparasion_Vector(testY, k):
    Y_Labeled = np.zeros((testY.shape[0], 1))

    #loops through all of Y predicted
    for i in range(0, Y_Labeled.shape[0]):
        if testY[i, 0] == k:
            Y_Labeled[i, 0] = 1
        else:
            Y_Labeled[i, 0] = -1

    return Y_Labeled
def One_Versus_All_Prediction(testX_norm, k):

    # For Ease of change in case of mistake
    digit_count = 10

    Votes = []
    for i in range(0,digit_count):
        #Load in Vectors
        Beta  = loaded_weights[f"Beta_{i}"]
        alpha = loaded_weights[f"alpha_{i}"]

        #Add alpha bias value to Results + Construct the Vote Matrix
        g_x = (testX_norm @ Beta) + alpha
        Votes.append(g_x)

    # Compute Predicted Values
    Votes              = np.hstack(Votes)
    Y_Predicted_Labels = np.argmax(Votes, axis=1).reshape(-1,1)

    #loops through all of Y predicted
    for i2 in range(0, Y_Predicted_Labels.shape[0]):
        if Y_Predicted_Labels[i2, 0] == k:
            Y_Predicted_Labels[i2, 0] = 1
        else:
            Y_Predicted_Labels[i2, 0] = -1

    return Y_Predicted_Labels
def One_Versus_One_Prediction(testX_norm, k):

    #For Ease of change in case of mistake
    digit_count = 10

    #Create Matrix to store Voting results
    Votes = np.zeros((testX_norm.shape[0],digit_count))

    # Load in vectors
    Y_Predicted_Labels = np.zeros((testX_norm.shape[0], 1))

    for i in range(0,digit_count-1):
        for j in range(i+1, digit_count):

            Beta  = loaded_weights[f"Beta_{i},{j}"]
            alpha = loaded_weights[f"alpha_{i},{j}"]

            g_x = (testX_norm @ Beta) + alpha

            #Increment the Values to the Vote Matrix
            for i2 in range(0,testX_norm.shape[0]):
                if g_x[i2, 0] >= 0:
                    Votes[i2, i] = Votes[i2, i] + 1
                else:
                    Votes[i2, j] = Votes[i2, j] + 1

    #Access the Vote matrix to extract the predicted value with the highest number of vote
    for i3 in range(0, Votes.shape[0]):

        Highest_Value = 0
        Predicted_Value = 0

        for j3 in range(0, digit_count):
            if (Votes[i3, j3] > Highest_Value):

                Highest_Value   = Votes[i3, j3]
                Predicted_Value = j3

        Y_Predicted_Labels[i3,0] = Predicted_Value

    #Now to format the predictions: 1 means matches k, while -1 means does not match k
    Y_Predicted = np.zeros((Y_Predicted_Labels.shape[0], 1))

    #loops through all of Y predicted
    for i5 in range(0, Y_Predicted_Labels.shape[0]):
        if Y_Predicted_Labels[i5, 0] == k:
            Y_Predicted[i5, 0] = 1
        else:
            Y_Predicted[i5, 0] = -1

    #Return the formatted vector
    return Y_Predicted

#Confusion Matrices
def One_Versus_All_Confusion_Matrix(testX_norm):

    #Create Confusion Matrix
    Confusion_Matrix = np.zeros((10,10), dtype=int)

    #Compare Matrix values
    for i2 in range(0, 10):

        # Create Actual Vector
        Actual = testY_comparasion_Vector(testY, i2)

        for j2 in range(0,10):

            # Create Predicted Vectors
            Predicted = One_Versus_All_Prediction(testX_norm, j2)

            #And compare their Labels
            for Y_index in range(0, testY.shape[0]):
                if (Actual[Y_index, 0] == 1 and Predicted[Y_index, 0] == 1):
                    Confusion_Matrix[i2, j2] = Confusion_Matrix[i2, j2] + 1

    return Confusion_Matrix
def One_Versus_One_Confusion_Matrix(testX_norm):

    #Create Confusion Matrix
    Confusion_Matrix = np.zeros((10,10), dtype=int)

    #Compare Matrix values
    for i in range(0, 10):

        #Create Actual Vector
        Actual = testY_comparasion_Vector(testY, i)

        for j in range(0,10):

            # Create Predicted Vectors
            Predicted = One_Versus_One_Prediction(testX_norm, j)

            #And compare their Labels
            for Y_index in range(0, testY.shape[0]):
                if (Actual[Y_index, 0] == 1 and Predicted[Y_index, 0] == 1):
                    Confusion_Matrix[i, j] = Confusion_Matrix[i, j] + 1

    return Confusion_Matrix

#Data Printouts
def plot_confusion_and_errors(cm, title="Confusion Matrix"):

    #cm : 2D numpy array, shape (10,10)
    #title : string, title for the plot

    # --- 1) Draw the heatmap ---
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel("Count", rotation=-90, va="bottom")

    # tick labels
    labels = np.arange(cm.shape[0])
    ax.set_xticks(labels)
    ax.set_yticks(labels)
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    # rotate the x tick labels for readability
    plt.setp(ax.get_xticklabels(), rotation=0, ha="right", rotation_mode="anchor")

    # annotate each cell with its count
    fmt = "d"
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, format(int(cm[i, j]), fmt),
                    ha="center", va="center", color=color)

    fig.tight_layout()
def Print_Error_Rates(Confusion_Matrix):

    Total_error = 0

    for i in range(0,10):

        Row_total = 0
        Error_count = 0

        for j in range(0,10):

            Row_total   = Row_total   + Confusion_Matrix[i,j]

            if (i != j):
                Total_error = Total_error + Confusion_Matrix[i,j]
                Error_count = Error_count + Confusion_Matrix[i,j]

        if (Row_total == 0)  : Row_total   = 1

        print(f"Percent error for {i} is {(Error_count/Row_total)*100}%", end="\n")

    print(f"Total error is {(Total_error / Confusion_Matrix.sum()) * 100}%", end="\n")
    print(Confusion_Matrix.sum())

    return (Total_error / Confusion_Matrix.sum())*100

#----------------------------------------------------------------------

# Task 1.1
#save_all_weights()
loaded_weights = load_all_weights()

def main():

    #Task 1.2
    OVA_cm  = One_Versus_All_Confusion_Matrix(testX_norm)
    OVO_cm  = One_Versus_One_Confusion_Matrix(testX_norm)

    plot_confusion_and_errors(OVA_cm, title="One Versus All Confusion Matrix")
    plot_confusion_and_errors(OVO_cm, title="One Versus One Confusion Matrix")

    print("\nOne Versus All Error Rates:")
    Print_Error_Rates(OVA_cm)
    print("\nOne Versus One Error Rates:")
    Print_Error_Rates(OVO_cm)

    plt.show()

if __name__ == "__main__":
    main()