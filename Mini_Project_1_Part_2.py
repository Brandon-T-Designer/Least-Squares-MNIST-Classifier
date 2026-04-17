from Mini_Project_1_Part_1 import *

#Task #2 Code--------------------------------------------------

# Generates the normal matrix W and the normal vector b
def Generate_W_and_b(L,d):
    W_b = np.random.normal(0, 1, (d + 1, L))
    return W_b

#Create functions defining our other functions
def Identity_h_of_x(trainX_norm, Wb):
    #Generate a vector filled with ones, and append the ones vector to our train of X
    Ones = np.ones((trainX_norm.shape[0],1))
    trainX_norm_appended = np.hstack((trainX_norm, Ones))

    #Return the result of our appended trainX_norm matrix multiplied with W_b, our theta value, which is by definition, our g(x) = x
    Identity = trainX_norm_appended @ Wb
    return Identity
def Sigmoid_h_of_x(trainX_norm, Wb):

    Identity = Identity_h_of_x(trainX_norm, Wb)
    Sigmoid = 1/(1 + np.exp(-Identity))

    return Sigmoid
def Sinusoidal_h_of_x(trainX_norm, Wb):

    Identity = Identity_h_of_x(trainX_norm, Wb)
    sin_x = np.sin(Identity)

    return sin_x
def ReLU_h_of_x(trainX_norm, Wb):

    Identity = Identity_h_of_x(trainX_norm, Wb)
    ReLU = np.maximum(Identity, 0)

    return ReLU

#Pickle the necessary vectors for part 2.1

#Make sure that L_values, L_Names and L_Features are defined before calling this function
#Load all the Weights Back
def save_all_weights_with_L(trainY, trainX_norm, filename = "transformed_weights.pkl"):
    with open(filename, "wb") as file:
        for L in L_Values:
            Wb = Generate_W_and_b(L, trainX_norm.shape[1])
            pickle.dump({f"Wb={L}": Wb}, file)

            # BUILD feature_dict AUTOMATICALLY FROM YOUR TWO LISTS
            feature_dict = {
                name: func(trainX_norm, Wb)
                for name, func in zip(L_Names, L_Features)
            }

            for feat_name, transformed_X in feature_dict.items():
                # One-vs-All
                for i in range(10):
                    Beta, alpha = Beta_and_alpha_Vals_One_Versus_All(trainY, transformed_X, i)
                    pickle.dump({f"{feat_name}_L={L}_Beta_{i}": Beta}, file)
                    pickle.dump({f"{feat_name}_L={L}_alpha_{i}": alpha}, file)

                # One-vs-One
                for i in range(9):
                    for j in range(i+1, 10):
                        Beta, alpha = Beta_and_alpha_Vals_One_Versus_One(trainY, transformed_X, i, j)
                        pickle.dump({f"{feat_name}_L={L}_Beta_{i},{j}": Beta}, file)
                        pickle.dump({f"{feat_name}_L={L}_alpha_{i},{j}": alpha}, file)
def load_all_weights():

    weights = {}
    with open("transformed_weights.pkl", "rb") as file:
        while True:
            try:
                data = pickle.load(file)
                weights.update(data)
            except EOFError:
                break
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
def One_Versus_All_Transformed_Prediction(testX_norm, k, feature_name, L_Value):

    # For Ease of change in case of mistake
    digit_count = 10

    Votes = []
    for i in range(0,digit_count):
        #Load in Vectors
        Beta  = transformed_weights[f"{feature_name}_L={L_Value}_Beta_{i}"]
        alpha = transformed_weights[f"{feature_name}_L={L_Value}_alpha_{i}"]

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
def One_Versus_One_Transformed_Prediction(testX_norm, k, feature_name, L_Value):

    #For Ease of change in case of mistake
    digit_count = 10

    #Create Matrix to store Voting results
    Votes = np.zeros((testX_norm.shape[0],digit_count))

    # Load in vectors
    Y_Predicted_Labels = np.zeros((testX_norm.shape[0], 1))

    for i in range(0,digit_count-1):
        for j in range(i+1, digit_count):

            Beta  = transformed_weights[f"{feature_name}_L={L_Value}_Beta_{i},{j}"]
            alpha = transformed_weights[f"{feature_name}_L={L_Value}_alpha_{i},{j}"]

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
def One_Versus_All_Transformed_Confusion_Matrix(testX_norm, feature_name, L_Value):

    #Create Confusion Matrix
    Confusion_Matrix = np.zeros((10,10), dtype=int)

    #Compare Matrix values
    for i2 in range(0, 10):

        # Create Actual Vector
        Actual = testY_comparasion_Vector(testY, i2)

        for j2 in range(0,10):

            # Create Predicted Vectors
            Predicted = One_Versus_All_Transformed_Prediction(testX_norm, j2, feature_name, L_Value)

            #And compare their Labels
            for Y_index in range(0, testY.shape[0]):
                if (Actual[Y_index, 0] == 1 and Predicted[Y_index, 0] == 1):
                    Confusion_Matrix[i2, j2] = Confusion_Matrix[i2, j2] + 1

    return Confusion_Matrix
def One_Versus_One_Transformed_Confusion_Matrix(testX_norm, feature_name, L_Value):

    #Create Confusion Matrix
    Confusion_Matrix = np.zeros((10,10), dtype=int)

    #Compare Matrix values
    for i in range(0, 10):

        #Create Actual Vector
        Actual = testY_comparasion_Vector(testY, i)

        for j in range(0,10):

            # Create Predicted Vectors
            Predicted = One_Versus_One_Transformed_Prediction(testX_norm, j, feature_name, L_Value)

            #And compare their Labels
            for Y_index in range(0, testY.shape[0]):
                if (Actual[Y_index, 0] == 1 and Predicted[Y_index, 0] == 1):
                    Confusion_Matrix[i, j] = Confusion_Matrix[i, j] + 1

    return Confusion_Matrix
#----------------------------------------------------------------------

#Task 2.1
#Create the weights for all the relevant vectors

#L_Values    = [1, 10, 100, 1000, 10000]
L_Values    = np.linspace(20, 1000, num=50, dtype=int).tolist()
L_Names     = ["identity", "sigmoid", "sinusoidal", "relu"]
L_Features  = [Identity_h_of_x, Sigmoid_h_of_x, Sinusoidal_h_of_x, ReLU_h_of_x]

# Save the necessary weights, then load them back
#save_all_weights_with_L(trainY, trainX_norm)
transformed_weights = load_all_weights()

def main():

    #Task 2.2 - Part_1
    L = 1000
    Wb = transformed_weights[f"Wb={L}"]
    for feat_name, feat_func in zip(L_Names, L_Features):
        # 1) transform the test set
        X_t = feat_func(testX_norm, Wb)

        # 2) build the two confusion matrices
        OVA_cm = One_Versus_All_Transformed_Confusion_Matrix(
            X_t,
            feature_name=feat_name,
            L_Value=L
        )

        OVO_cm = One_Versus_One_Transformed_Confusion_Matrix(
            X_t,
            feature_name=feat_name,
            L_Value=L
        )

        # 3) plot & print
        plot_confusion_and_errors(OVA_cm, title=f"OVA Confusion – {feat_name}, L={L}")
        print(f"\nOne‑vs‑All ({feat_name}, L={L}) error rates:")
        Print_Error_Rates(OVA_cm)

        plot_confusion_and_errors(OVO_cm, title=f"OVO Confusion – {feat_name}, L={L}")
        print(f"\nOne‑vs‑One ({feat_name}, L={L}) error rates:")
        Print_Error_Rates(OVO_cm)

    #Task 2.2 - Part_2

    #Create list of Y values for different functions
    #Then iterate over every transformation
    All_OvA_Y_Values = []
    All_OvO_Y_Values = []
    for feat_name, feat_func in zip(L_Names, L_Features):

        #Store the Y values of the current transformation function
        Current_OvA_Y_Values = []
        Current_OvO_Y_Values = []

        #Iterate over L Values
        for L in L_Values:

            #Retrieve the proper corresponding Wb matrix
            #Then calculate the properly transformed input values
            Wb = transformed_weights[f"Wb={L}"]
            X_t = feat_func(testX_norm, Wb)

            #Print out error values and append the final result to Current_Y_Values

            #One Versus All Y values
            print(f"\nOne‑vs‑All ({feat_name}, L={L}) error rates:")
            Cm = One_Versus_All_Transformed_Confusion_Matrix(X_t, feat_name, L)
            Current_OvA_Y_Values.append(Print_Error_Rates(Cm))

            #One Versus One Y values
            print(f"\nOne‑vs‑One ({feat_name}, L={L}) error rates:")
            Cm = One_Versus_One_Transformed_Confusion_Matrix(X_t, feat_name, L)
            Current_OvO_Y_Values.append(Print_Error_Rates(Cm))

        #Bundle the Y_Values and the feature name into a final tuple
        #Then store the tuple in the corresponding Y_Values list

        # One Versus All
        OvA_Result = (feat_name , Current_OvA_Y_Values)
        All_OvA_Y_Values.append(OvA_Result)

        # One Versus One
        OvO_Result = (feat_name , Current_OvO_Y_Values)
        All_OvO_Y_Values.append(OvO_Result)

    #Next Graph your results

    # One-vs-All
    plt.figure(figsize=(6,4))
    for feat_name, errors in All_OvA_Y_Values:
        plt.plot(L_Values, errors, marker='o', label=feat_name.capitalize())
    plt.xlabel("Number of features L")
    plt.ylabel("Error rate (%)")
    plt.title("One-vs-All: Error vs L")
    plt.legend(title="Feature map")
    plt.grid(True)

    # One-vs-One
    plt.figure(figsize=(6,4))
    for feat_name, errors in All_OvO_Y_Values:
        plt.plot(L_Values, errors, marker='o', label=feat_name.capitalize())
    plt.xlabel("Number of features L")
    plt.ylabel("Error rate (%)")
    plt.title("One-vs-One: Error vs L")
    plt.legend(title="Feature map")
    plt.grid(True)

    plt.show()

if __name__ == "__main__":
    main()