import yfinance as yf
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

def get_ticker():
    input_ticker = input('Type in Ticker for the company from \'finance.yahoo.com\': ')
    return yf.Ticker(input_ticker)

def get_data_frame(ticker, chosen_period = '2y'):
    return ticker.history(period= chosen_period)

def rolling_mean(data_column, value):
    return data_column.rolling(value).mean()

def prepare_data_frame(df, specialization = None):
    # stock price
    df = df[['Close']].copy()
    
    # build features
    df['1d_ago'] = df['Close'].shift(1)
    df['2d_ago'] = df['Close'].shift(2)
    df['3d_ago'] = df['Close'].shift(3)
    df['4d_ago'] = df['Close'].shift(4)
    df['5d_ago'] = df['Close'].shift(5)
    
    # simple moving average
    df['sma_5_prev'] = rolling_mean(df['Close'], 5).shift(1)
    df['sma_20_prev'] = rolling_mean(df['Close'], 20).shift(1)
    
    if specialization:
        spec_col_name = f'next_{specialization}_day'
        
        df[spec_col_name] = df['Close'].shift(-specialization)
        
        #removing empty rows
        df = df.dropna()
        
        return df, spec_col_name
    else:
        #removing empty rows
        df = df.dropna()
        
        return df

def divide_train_test_data(df, spec_col_name = None):
    # divide data
    
    features = get_feature_names()
    
    X = df[features]
    
    if spec_col_name:        
        y = df[spec_col_name]
    else:        
        y = df['Close']
    
    return train_test_split(X, y, shuffle=False, train_size= 0.8)

def build_model(divided_data):
    (X_train, X_test, y_train, y_test) = divided_data
    
    model = LinearRegression()
    
    model.fit(X_train, y_train)
        
    review = model_review(X_test, y_test, model)
    
    review = round(review, 2)
    
    print(f'Model weights: {model.coef_}')
    print(f'Mean absolute error: {review}$.')
    
    return model, review

def model_review(X_test, y_test, model):
    return mean_absolute_error(y_test, model.predict(X_test))

def get_feature_names():
    return ['1d_ago', '2d_ago', '3d_ago', '4d_ago', '5d_ago', 'sma_5_prev', 'sma_20_prev']

def predict_price(model, dataframe):
    
    last_5_days_values = dataframe['Close'].values[-5:]
    sma_5 = rolling_mean(dataframe['Close'], 5).iloc[-1]
    sma_20 = rolling_mean(dataframe['Close'], 20).iloc[-1]
    
    current_features = list(last_5_days_values)[::-1] + [sma_5] + [sma_20]
    
    feature_names = get_feature_names()
    
    X_pred = pd.DataFrame([current_features], columns= feature_names)
    
    prediction = model.predict(X_pred)[0]
    
    clean_prediction = float(prediction)
    
    rounded_result = round(clean_prediction, 2)
    
    print(f'Predicted value: {rounded_result}$.')
    
    return rounded_result

def add_predictions_to_history(last_30_days_df, predictions):
    df_temp = last_30_days_df.copy()
    
    if not isinstance(predictions, list):
        predictions = [predictions]
    
    for i in range(len(predictions)):
        last_df_date = df_temp.index[-1]
    
        next_date = last_df_date + pd.Timedelta(days = 1)
        
        new_row = pd.DataFrame({"Close": predictions[i]}, index = [next_date])
        
        df_temp = pd.concat([df_temp, new_row])
    
    return df_temp

def visualize_results(df, model_error):
    # because we use df with combined history (30days) and predictions
    history_df = df.iloc[:30]
    
    # we have to use 29, because if we use 30 (which seems reasonable) there will be a gap between lines
    prediction_df = df.iloc[29:]
    
    plt.figure(figsize=(10, 5))
    
    # drawing
    plt.plot(history_df.index, history_df['Close'], label="History", color="green")
    plt.plot(prediction_df.index, prediction_df['Close'], label="Predictions", color="red", linestyle="--", marker="o")
    
    # descriptions
    plt.title(f'Forecast (MAE: {model_error}$)')
    plt.xlabel("Date")
    plt.ylabel("Price ($)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    print(">> Plot generated. Close its window to continue.")
    
    plt.show()

def recursive_forecasting(dataframe):    
    print("-" * 50)
    
    # get days to predict
    while True:
        try:
            days = int(input('How many days of prediction are you looking for?'))
            
            if days <=0:
                print(f'Please enter a positive number greater than 0.')
                continue
            
            break
        except ValueError:
            print(f'Invalid input. Expecting whole number (integer).')
    
    # model building    
    df_prepared = prepare_data_frame(dataframe)
    
    divided_data = divide_train_test_data(df_prepared)
    
    model, model_error = build_model(divided_data)
    
    # predicting days recursive
    df_temp = dataframe.tail(30)
    
    predictions = []
    
    for i in range(days):
        prediction = predict_price(model, df_temp)
        
        predictions.append(prediction)
        
        # taking last known date in df
        last_date = df_temp.index[-1]
        
        # Timedelta creates an object which represents "time passsage" - create an object which lasts 1 day
        next_date = last_date + pd.Timedelta(days = 1)
        
        # we need to give it an index so the next predict_price() would know what the last 5 days are going to be
        new_row = pd.DataFrame({'Close': [prediction]}, index = [next_date])
        
        df_temp = pd.concat([df_temp, new_row]) 
    
    # calculate cumulated error
    model_error = round(model_error * (days ** 0.5), 2)
    
    return predictions, model_error

def direct_forecasting(dataframe):        
    print("-" * 50)
    
    df_prepared = prepare_data_frame(dataframe)
    
    divided_data = divide_train_test_data(df_prepared)
    
    model, model_error = build_model(divided_data)
    
    prediction = predict_price(model, dataframe.tail(30))
    
    return prediction, model_error

def direct_multi_step_forecasting(dataframe):    
    print("-" * 50)
    
    while True:
        try:
            days = int(input('How many days of prediction are you looking for?'))
            
            if days <=0:
                print(f'Please enter a positive number greater than 0.')
                continue
            
            break
        except ValueError:
            print(f'Invalid input. Expecting whole number (integer).')
    
    # get data    
    df_for_predicting = dataframe.tail(30)
    
    df_temp = dataframe.copy()
    
    predictions = []
    
    model_errors = []
    
    # for each day we create a specialize model and we count the prediction
    for i in range(1, days + 1):
        prepared_data, spec_col_name = prepare_data_frame(df_temp, i)
        
        divided_data = divide_train_test_data(prepared_data, spec_col_name)

        model, model_error = build_model(divided_data)
        
        model_errors.append(model_error)
        
        prediction = predict_price(model, df_for_predicting)
        
        predictions.append(prediction)
    
    print(f'Predictions for the next {days} days: {predictions}')
    
    avg_error = round(sum(model_errors) / len(model_errors), 2)
    
    print(f'Average error: {avg_error}')
    
    return predictions, avg_error

def handle_model_type(options, dataframe):
    
    results = []
    
    while True:
    
        if results:
            print(f'Your current predictions:')
            for result in results:
                print(result)
            print('-' * 50)
        
        print(f'What action do you want to take?')
        print(f'Available options:')
        print(f'1. Direct Forecasting for tomorrow.')
        print(f'2. Recursive Forecasting for chosen amount of days.')
        print(f'3. Direct Multi-Step Forecasting for chosen amount of days.')
        print(f'4. Choose another ticker.')
        print(f'5. Exit script.')
        
        try:
            model_type = int(input('Your choice: '))
        except ValueError:
            print(f'Invalid input. Expecting a whole number (integer).')
            
            continue
        
        if model_type not in options:
            print(f'Please enter a valid option.')
            
            continue
        elif model_type == 1:
            dir_forecast, model_error = direct_forecasting(dataframe)
            
            df_with_pred = add_predictions_to_history(dataframe.tail(30), dir_forecast)
            
            visualize_results(df_with_pred, model_error)
            
            results.append(f'Direct forecasting: {dir_forecast}.')
        elif model_type == 2:
            recur_forecast, model_error = recursive_forecasting(dataframe)
            
            df_with_pred = add_predictions_to_history(dataframe.tail(30), recur_forecast)
            
            visualize_results(df_with_pred, model_error)
            
            results.append(f'Recursive forecasting: {recur_forecast}')            
        elif model_type == 3:
            dir_multi_forecast, model_error = direct_multi_step_forecasting(dataframe)
            
            df_with_pred = add_predictions_to_history(dataframe.tail(30), dir_multi_forecast)
            
            visualize_results(df_with_pred, model_error)
            
            results.append(f'Direct multi-step forecasting: {dir_multi_forecast}')
        elif model_type == 4:
            return True
        elif model_type == 5:
            return False

def project_forecast():
    print("=" * 50)
    
    options = [1,2,3,4,5]
    
    while True:    
        ticker = get_ticker()
        
        try:
            print(f'Getting data ...')
            dataframe = get_data_frame(ticker, '2y')
            
            if dataframe.empty:
                print(f' Error: No data found.')
                
                continue
            
        except Exception as e:
            print(f'Error downloading data: {e}. Try another ticker.')
            
            continue
        
        user_wants_another_ticker = handle_model_type(options, dataframe)
        
        if user_wants_another_ticker == False:
            print(f'Exiting the script. Goodbye.')
            
            break
    


if __name__ == "__main__":
    
    project_forecast()