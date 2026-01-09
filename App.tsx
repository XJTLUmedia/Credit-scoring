
import React, { useState, useCallback, useMemo, useEffect } from 'react';
import { StepCard } from './components/StepCard';
import { CodeBlock } from './components/CodeBlock';
import { RocCurveChart } from './components/RocCurveChart';
import { RegressionPlot } from './components/RegressionPlot';
import { suggestCreditDatasets, debugPythonCode } from './services/geminiService';
import { initPyodide, runPython, writeFile } from './services/pyodideService';
import type { Dataset } from './types';
import { WandIcon } from './components/icons/WandIcon';
import { PlayIcon } from './components/icons/PlayIcon';
import { SpinnerIcon } from './components/icons/SpinnerIcon';
import { SparklesIcon } from './components/icons/SparklesIcon';


const parseCSV = (csvText: string): { headers: string[], data: Record<string, any>[] } => {
    try {
        const lines = csvText.trim().split('\n');
        if (lines.length < 2) return { headers: [], data: [] };
        const headers = lines[0].split(',').map(h => h.trim().replace(/"/g, ''));
        const data = lines.slice(1).map(line => {
            const values = line.split(',').map(v => v.trim().replace(/"/g, ''));
            const entry: Record<string, any> = {};
            headers.forEach((header, index) => {
                entry[header] = values[index];
            });
            return entry;
        });
        return { headers, data };
    } catch (e) {
        console.error("Failed to parse CSV", e);
        return { headers: [], data: [] };
    }
};

const generateRocData = (auc: number) => {
    const data = [];
    const p = (1 / Math.max(0.5, auc)) - 1;
    for (let i = 0; i <= 10; i++) {
        const fpr = i / 10;
        let tpr = Math.pow(fpr, p);
        if (isNaN(tpr)) tpr = 0;
        data.push({ fpr, tpr: Math.min(1.0, tpr) });
    }
    if (data[data.length - 1].tpr < 1.0 || data.length === 0) {
        data.push({ fpr: 1.0, tpr: 1.0 });
    }
    return data;
};

const generateRegressionData = (r2: number) => {
    const data = [];
    const spread = (1 - r2) * 50;
    for (let i = 0; i < 50; i++) {
        const actual = Math.random() * 100;
        const noise = (Math.random() - 0.5) * spread;
        const predicted = Math.max(0, actual + noise);
        data.push({ actual, predicted });
    }
    return data;
};

const App: React.FC = () => {
    // Pyodide State
    const [pyodideMessage, setPyodideMessage] = useState('Initializing...');
    const [isPyodideReady, setIsPyodideReady] = useState(false);

    // File & Config State
    const [fileName, setFileName] = useState<string>('');
    const [fileHeaders, setFileHeaders] = useState<string[]>([]);
    const [targetColumn, setTargetColumn] = useState<string>('');
    const [problemType, setProblemType] = useState<'classification' | 'regression'>('classification');
    const [isConfigured, setIsConfigured] = useState(false);

    // Pipeline Parameters State
    const [trainSplit, setTrainSplit] = useState(70);
    const [validationSplit, setValidationSplit] = useState(15);
    const testSplit = 100 - trainSplit - validationSplit;
    const [nEstimators, setNEstimators] = useState(100);
    const [maxDepth, setMaxDepth] = useState(10);
    const [noiseLevel, setNoiseLevel] = useState(10);

    // Simulated Metrics State (for placeholders)
    const [simulatedAuc, setSimulatedAuc] = useState(0.82);
    const [simulatedR2, setSimulatedR2] = useState(0.75);

    // Gemini API State
    const [datasets, setDatasets] = useState<Dataset[]>([]);
    const [isLoading, setIsLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    
    // Interactive state
    const [codeSnippets, setCodeSnippets] = useState<Record<string, string>>({});
    const [stepOutputs, setStepOutputs] = useState<Record<string, string>>({});
    const [executionProgress, setExecutionProgress] = useState<Record<string, boolean>>({});
    const [runningSteps, setRunningSteps] = useState<Set<string>>(new Set());
    const [debuggingSteps, setDebuggingSteps] = useState<Set<string>>(new Set());
    const [plotImages, setPlotImages] = useState<Record<string, string>>({});
    const [stepErrors, setStepErrors] = useState<Record<string, string>>({});


    useEffect(() => {
        const loadPyodide = async () => {
            await initPyodide(setPyodideMessage);
            setIsPyodideReady(true);
        };
        loadPyodide();
    }, []);

    const getStepCode = useCallback((stepKey: string): string => {
        const classification = problemType === 'classification';
        switch (stepKey) {
            case 'step2':
                return `import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# Load data
df = pd.read_csv('${fileName || 'your_data.csv'}')

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Separate numeric and categorical columns
# Exclude the target column from this list for now
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.drop('${targetColumn || 'target_column'}', errors='ignore')
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.drop('${targetColumn || 'target_column'}', errors='ignore')

# Handle missing values
for col in numerical_cols:
    df[col].fillna(df[col].median(), inplace=True)
for col in categorical_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Create preprocessing pipelines for both numeric and categorical data
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ], remainder='passthrough')

# NOTE: The target column will be handled separately in the next step
# This step just prepares the dataframe.
print("Data cleaned and preprocessed successfully.")
print("Sample of cleaned data (before scaling/encoding):")
print(df.head())`;
            case 'step3':
                return `from sklearn.model_selection import train_test_split
import pandas as pd

# Drop rows with missing target values
df.dropna(subset=['${targetColumn || 'target_column'}'], inplace=True)

# Define features (X) and target (y)
X = df.drop('${targetColumn || 'target_column'}', axis=1)
y = df['${targetColumn || 'target_column'}']

# First split: separate test set
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=${(testSplit / 100).toFixed(2)}, random_state=42, stratify=(y if ${classification ? 'True' : 'False'} else None)
)

# Save the untransformed test set for the final simulation step
X_test.to_csv('untransformed_X_test.csv', index=False)
print("Saved raw test features to untransformed_X_test.csv for later use.")

# Second split: separate training and validation sets
validation_proportion = ${(validationSplit / (trainSplit + validationSplit)).toFixed(2)}
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=validation_proportion, random_state=42, stratify=(y_train_val if ${classification ? 'True' : 'False'} else None)
)

# Apply the transformations (fit on train, transform all)
# NOTE: This assumes 'preprocessor' was defined in the previous step's global scope
preprocessor.fit(X_train)
X_train = preprocessor.transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)
X_train_val = preprocessor.transform(X_train_val)


print(f"Training set shape: {X_train.shape}")
print(f"Validation set shape: {X_val.shape}")
print(f"Test set shape: {X_test.shape}")`;
            case 'step4':
                return classification ?
`from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Logistic Regression
lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_val)
print(f"Logistic Regression Accuracy: {accuracy_score(y_val, lr_preds):.4f}")

# Random Forest
# NOTE: Using fewer estimators for faster in-browser execution.
rf = RandomForestClassifier(random_state=42, n_estimators=20)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_val)
print(f"Random Forest Accuracy: {accuracy_score(y_val, rf_preds):.4f}")`
:
`from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_val)
print(f"Linear Regression MSE: {mean_squared_error(y_val, lr_preds):.4f}")

# Random Forest
# NOTE: Using fewer estimators for faster in-browser execution.
rf = RandomForestRegressor(random_state=42, n_estimators=20)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_val)
print(f"Random Forest MSE: {mean_squared_error(y_val, rf_preds):.4f}")`;
            case 'step5':
                return `from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import ${classification ? 'RandomForestClassifier' : 'RandomForestRegressor'}

# NOTE: The parameter grid is kept small to ensure the search completes
# in a reasonable amount of time in the browser environment.
param_grid = {
    'n_estimators': [50, ${nEstimators}],
    'max_depth': [5, ${maxDepth}, 15]
}

model = ${classification ? 'RandomForestClassifier' : 'RandomForestRegressor'}(random_state=42)
# Use smaller CV for faster browser execution
grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=2, n_jobs=-1, verbose=2)
grid_search.fit(X_train_val, y_train_val) # Use combined train+val set

print(f"Best parameters found: {grid_search.best_params_}")`;
            case 'step6':
                return `import joblib

# Best model from GridSearchCV
final_model = grid_search.best_estimator_

# Train on the full training + validation dataset
final_model.fit(X_train_val, y_train_val)

# Save the model and the preprocessor to files
joblib.dump(final_model, 'credit_model.pkl')
joblib.dump(preprocessor, 'preprocessor.pkl')

print("Final model and preprocessor saved as credit_model.pkl and preprocessor.pkl")`;
            case 'step7':
                return classification ?
`import joblib
from sklearn.metrics import classification_report

loaded_model = joblib.load('credit_model.pkl')
y_pred = loaded_model.predict(X_test)

report = classification_report(y_test, y_pred)
print("Classification Report on Test Set:")
print(report)`
:
`import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

loaded_model = joblib.load('credit_model.pkl')
y_pred = loaded_model.predict(X_test)

print("Regression Metrics on Test Set:")
print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, y_pred):.4f}")
print(f"Mean Squared Error (MSE): {mean_squared_error(y_test, y_pred):.4f}")
print(f"R-squared (R²): {r2_score(y_test, y_pred):.4f}")`;
            case 'step8':
                return `import numpy as np
from sklearn.metrics import ${classification ? 'accuracy_score' : 'r2_score'}

noise_level_percent = ${noiseLevel}
noise_factor = noise_level_percent / 100.0

# Create a copy to avoid altering the original test set
X_test_noisy = X_test.copy()

# Add noise. Note: X_test is a sparse matrix if categorical features exist
# so we convert to array to add noise.
if hasattr(X_test_noisy, "toarray"):
    X_test_noisy = X_test_noisy.toarray()

noise = np.random.normal(0, noise_factor, X_test_noisy.shape)
X_test_noisy = X_test_noisy + noise

y_pred_noisy = loaded_model.predict(X_test_noisy)
metric_noisy = ${classification ? 'accuracy_score' : 'r2_score'}(y_test, y_pred_noisy)

print(f"Stress test complete. Noise at {noise_level_percent}% applied.")
print(f"New ${classification ? 'Accuracy' : 'R-squared'} on noisy data: {metric_noisy:.4f}")`;
            case 'step9':
                return classification ?
`import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import io, base64

# The positive class is typically the second element in the classes_ attribute
# This handles cases where the target is not 0/1 (e.g., 'N'/'Y')
positive_class = loaded_model.classes_[1]

y_probs = loaded_model.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_probs, pos_label=positive_class)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.tight_layout()

# Save to buffer and encode
buf = io.BytesIO()
plt.savefig(buf, format='png')
buf.seek(0)
img_str = base64.b64encode(buf.read()).decode('utf-8')
plt.close()
print(f"PYODIDE_PLOT_BASE64:{img_str}")`
:
`import matplotlib.pyplot as plt
import io, base64

plt.figure(figsize=(6, 5))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Fit')
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title('Actual vs. Predicted Values')
plt.legend()
plt.tight_layout()

# Save to buffer and encode
buf = io.BytesIO()
plt.savefig(buf, format='png')
buf.seek(0)
img_str = base64.b64encode(buf.read()).decode('utf-8')
plt.close()
print(f"PYODIDE_PLOT_BASE64:{img_str}")`;
            case 'step10':
                return `from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# These would be loaded once at startup
model = joblib.load('credit_model.pkl')
preprocessor = joblib.load('preprocessor.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    df_input = pd.DataFrame([data])
    
    # Apply the same preprocessing
    transformed_input = preprocessor.transform(df_input)
    
    prediction = model.predict(transformed_input)
    ${classification ? `probability = model.predict_proba(transformed_input)` : ''}
    
    return jsonify({
        'prediction': prediction[0].tolist(),
        ${classification ? `'probability_class_0': probability[0][0].tolist(),` : ''}
        ${classification ? `'probability_class_1': probability[0][1].tolist()` : ''}
    })

if __name__ == '__main__':
    # This part cannot be run in the browser.
    # It's for showing how you would deploy this.
    print("Flask server code is ready for deployment.")
    # app.run(port=5000)
`;
            case 'step11':
                return `curl -X POST http://127.0.0.1:5000/predict \\
-H "Content-Type: application/json" \\
-d '{"feature1": 123, "feature2": 45.6, "...": "..."}' # Replace with actual feature names and values`;
            case 'step12':
                return `import json
import csv
import time
import pandas as pd
import joblib

LOG_FILE = 'evaluation_log.csv'
print(f"Writing simulation log to {LOG_FILE} in virtual filesystem...")

# Load the model and preprocessor from saved files
model = joblib.load('credit_model.pkl')
preprocessor = joblib.load('preprocessor.pkl')

# Load the raw test data saved from Step 3
# Use the first 100 rows as sample inputs for the simulation
try:
    sample_inputs = pd.read_csv('untransformed_X_test.csv').head(100)
except FileNotFoundError:
    print("Error: 'untransformed_X_test.csv' not found. Please re-run Step 3.")
    # Exit gracefully if file is not found
    sample_inputs = pd.DataFrame()

if not sample_inputs.empty:
    with open(LOG_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['timestamp', 'input_data', 'prediction', 'response_time_ms'])

        for _, row in sample_inputs.iterrows():
            start_time = time.time()
            sample_input_dict = row.to_dict()
            
            # Simulate receiving a single raw data input
            df_input = pd.DataFrame([sample_input_dict])
            
            # Apply the loaded preprocessor
            transformed_input = preprocessor.transform(df_input)
            
            # Make a prediction
            prediction = model.predict(transformed_input)
            
            end_time = time.time()
            
            writer.writerow([
                time.time(),
                json.dumps(sample_input_dict),
                prediction[0],
                (end_time - start_time) * 1000
            ])

    # Print the first few lines of the log file for verification
    with open(LOG_FILE, 'r') as f:
        for i, line in enumerate(f):
            if i > 5: break
            print(line.strip())

    print("...")
    print(f"Simulation complete. {len(sample_inputs)} requests logged.")
`;
            default: return '';
        }
    }, [fileName, targetColumn, problemType, testSplit, validationSplit, trainSplit, nEstimators, maxDepth, noiseLevel]);

    useEffect(() => {
        const stepKeys = ['step2', 'step3', 'step4', 'step5', 'step6', 'step7', 'step8', 'step9', 'step10', 'step11', 'step12'];
        const initialCode: Record<string, string> = {};
        stepKeys.forEach(key => {
            initialCode[key] = getStepCode(key);
        });
        setCodeSnippets(initialCode);
        setStepOutputs({});
        setExecutionProgress({});
        setPlotImages({});
        setStepErrors({});
    }, [isConfigured, getStepCode]);


    const handleCodeChange = (stepKey: string, newCode: string) => {
        setCodeSnippets(prev => ({ ...prev, [stepKey]: newCode }));
    };

    const handleRunStep = async (stepKey: string) => {
        // Clear previous error for this step on a new run attempt
        setStepErrors(prev => {
            const newErrors = { ...prev };
            delete newErrors[stepKey];
            return newErrors;
        });

        // Special handling for non-runnable steps
        if (stepKey === 'step10' || stepKey === 'step11') {
            setRunningSteps(prev => new Set(prev).add(stepKey));
            await new Promise(resolve => setTimeout(resolve, 1000));
            let output = '';
            if (stepKey === 'step10') {
                 output = ` * Serving Flask app 'app'\n * Running on http://127.0.0.1:5000\n(This is a simulation. A real server cannot be started in the browser.)`;
            } else {
                 output = problemType === 'classification' ? `{ "prediction": 1, "probability_class_1": 0.69 }` : `{ "prediction": 45000.50 }`;
                 output = `Simulated API Response:\n${output}`;
            }
            setStepOutputs(prev => ({ ...prev, [stepKey]: output }));
            setExecutionProgress(prev => ({ ...prev, [stepKey]: true }));
            setRunningSteps(prev => {
                const newSet = new Set(prev);
                newSet.delete(stepKey);
                return newSet;
            });
            return;
        }

        setRunningSteps(prev => new Set(prev).add(stepKey));
        setStepOutputs(prev => ({ ...prev, [stepKey]: 'Executing Python code...' }));
        
        const codeToRun = codeSnippets[stepKey] || '';
        try {
            let output = await runPython(codeToRun);
            
            if (output.includes("PYODIDE_PLOT_BASE64:")) {
                const parts = output.split("PYODIDE_PLOT_BASE64:");
                const base64Img = parts[1].trim();
                setPlotImages(prev => ({ ...prev, [stepKey]: `data:image/png;base64,${base64Img}`}));
                output = parts[0].trim() || "Plot generated successfully.";
            }
             setStepOutputs(prev => ({ ...prev, [stepKey]: output }));
             setExecutionProgress(prev => ({ ...prev, [stepKey]: true }));
        } catch (e: any) {
            const errorMessage = e.message.startsWith('Python Error:') ? e.message : `Error: ${e.message}`;
            setStepOutputs(prev => ({ ...prev, [stepKey]: errorMessage }));
            setStepErrors(prev => ({ ...prev, [stepKey]: errorMessage }));
            setExecutionProgress(prev => ({ ...prev, [stepKey]: false }));
        } finally {
            setRunningSteps(prev => {
                const newSet = new Set(prev);
                newSet.delete(stepKey);
                return newSet;
            });
        }
    };
    
    const handleAiFixCode = async (stepKey: string) => {
        const codeToFix = codeSnippets[stepKey] || '';
        const errorToFix = stepErrors[stepKey] || '';

        if (!codeToFix || !errorToFix) return;

        setDebuggingSteps(prev => new Set(prev).add(stepKey));
        setStepOutputs(prev => ({ ...prev, [stepKey]: `${errorToFix}\n\nAttempting to auto-debug with AI...` }));

        try {
            const fixedCode = await debugPythonCode(codeToFix, errorToFix);
            setCodeSnippets(prev => ({ ...prev, [stepKey]: fixedCode }));
            
            setStepErrors(prev => {
                const newErrors = { ...prev };
                delete newErrors[stepKey];
                return newErrors;
            });

            setStepOutputs(prev => ({ ...prev, [stepKey]: `AI has suggested a fix and updated the code above. Please review and run the step again.` }));

        } catch (debugError: any) {
            setStepOutputs(prev => ({ ...prev, [stepKey]: `${errorToFix}\n\nAuto-debug failed: ${debugError.message}` }));
        } finally {
            setDebuggingSteps(prev => {
                const newSet = new Set(prev);
                newSet.delete(stepKey);
                return newSet;
            });
        }
    };


    // Callbacks
    const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
        const file = e.target.files?.[0];
        if (file && file.type === "text/csv") {
            setFileName(file.name);
            const reader = new FileReader();
            reader.onload = (event) => {
                const text = event.target?.result as string;
                writeFile(file.name, text);
                const { headers } = parseCSV(text);
                setFileHeaders(headers);
                const commonTargets = ['target', 'label', 'class', 'default', 'score', 'prediction', 'y'];
                const foundTarget = headers.find(h => commonTargets.includes(h.toLowerCase()));
                setTargetColumn(foundTarget || (headers.length > 0 ? headers[headers.length - 1] : ''));
            };
            reader.readAsText(file);
            setIsConfigured(false);
        } else if (file) {
            alert("Please upload a valid CSV file.");
        }
    };
    
    const handleAnalyzeClick = () => {
        if (!targetColumn) {
            alert("Please select a target column.");
            return;
        }
        setIsConfigured(true);
    };

    const handleSuggestDatasets = useCallback(async () => {
        setIsLoading(true);
        setError(null);
        try {
            const result = await suggestCreditDatasets();
            setDatasets(result);
        } catch (err) {
            setError('Failed to fetch dataset suggestions. Please ensure your API key is configured correctly.');
            console.error(err);
        } finally {
            setIsLoading(false);
        }
    }, []);

    const handleTrainSplitChange = (e: React.ChangeEvent<HTMLInputElement>) => {
        const value = parseInt(e.target.value, 10);
        if (value + validationSplit <= 100) setTrainSplit(value);
    };

    const handleValidationSplitChange = (e: React.ChangeEvent<HTMLInputElement>) => {
        const value = parseInt(e.target.value, 10);
        if (value + trainSplit <= 100) setValidationSplit(value);
    };

    useEffect(() => {
        const nEstimatorsScore = 1 - Math.abs(nEstimators - 120) / 100;
        const maxDepthScore = 1 - Math.abs(maxDepth - 12) / 20;
        
        const newAuc = 0.75 + (nEstimatorsScore * 0.1) + (maxDepthScore * 0.1);
        setSimulatedAuc(Math.min(0.98, Math.max(0.6, newAuc)));

        const newR2 = 0.65 + (nEstimatorsScore * 0.15) + (maxDepthScore * 0.1);
        setSimulatedR2(Math.min(0.95, Math.max(0.5, newR2)));
    }, [nEstimators, maxDepth]);

    const rocData = useMemo(() => generateRocData(simulatedAuc), [simulatedAuc]);
    const regressionData = useMemo(() => generateRegressionData(simulatedR2), [simulatedR2]);
    
    const renderInteractiveBlock = (stepKey: string, prerequisiteKey: string | null, options: { language?: string; } = {}) => {
        const { language = 'python' } = options;
        const isRunnable = (!prerequisiteKey || executionProgress[prerequisiteKey]) && isPyodideReady;
        const isRunning = runningSteps.has(stepKey);
        const isDebugging = debuggingSteps.has(stepKey);
        const hasRun = executionProgress[stepKey];
        const hasError = !!stepErrors[stepKey];
        
        const getButtonContent = () => {
            if (isRunning) return <><SpinnerIcon className="w-5 h-5 mr-2 animate-spin" /> Running...</>;
            if (hasRun) return <>Run Complete</>;
            return <><PlayIcon className="w-5 h-5 mr-2" /> Run Step</>;
        };
        
        return (
            <>
                <CodeBlock 
                    language={language}
                    code={getStepCode(stepKey)} 
                    editable={isConfigured}
                    value={codeSnippets[stepKey] || ''}
                    onChange={(e) => handleCodeChange(stepKey, e.target.value)}
                />
                {isConfigured && (
                    <div className="mt-4 space-y-2">
                        <button 
                            onClick={() => handleRunStep(stepKey)}
                            disabled={!isRunnable || isRunning || hasRun || isDebugging}
                            className="w-full inline-flex items-center justify-center px-4 py-2 border border-transparent text-sm font-medium rounded-md shadow-sm text-white bg-indigo-600 hover:bg-indigo-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-indigo-500 disabled:bg-gray-500 disabled:cursor-not-allowed"
                        >
                           {getButtonContent()}
                        </button>
                        {hasError && !isRunning && (
                            <button
                                onClick={() => handleAiFixCode(stepKey)}
                                disabled={isDebugging}
                                className="w-full inline-flex items-center justify-center px-4 py-2 border border-transparent text-sm font-medium rounded-md shadow-sm text-white bg-purple-600 hover:bg-purple-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-purple-500 disabled:bg-gray-500"
                            >
                                {isDebugging ? (
                                    <><SpinnerIcon className="w-5 h-5 mr-2 animate-spin" /> Fixing Code...</>
                                ) : (
                                    <><SparklesIcon className="w-5 h-5 mr-2" /> AI Fix Code</>
                                )}
                            </button>
                        )}
                    </div>
                )}
                {stepOutputs[stepKey] && (
                    <div className="mt-4">
                        <h4 className="font-semibold text-gray-300">Output:</h4>
                        <pre className="p-3 mt-2 bg-gray-900 rounded-md text-sm whitespace-pre-wrap text-gray-300 border border-gray-700 max-h-60 overflow-y-auto">{stepOutputs[stepKey]}</pre>
                    </div>
                )}
            </>
        );
    };

    const steps = useMemo(() => [
        {
            title: "Upload & Configure Data",
            content: (
                <>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                        <div>
                            <h4 className="text-lg font-semibold mb-2 text-indigo-300">Option A: Upload Your Data</h4>
                            <div className="p-4 bg-gray-700/50 rounded-lg space-y-4">
                                <div>
                                    <label htmlFor="csv-upload" className="block text-sm font-medium text-gray-300 mb-1">Upload CSV File</label>
                                    <input type="file" id="csv-upload" accept=".csv" onChange={handleFileChange} className="block w-full text-sm text-gray-400 file:mr-4 file:py-2 file:px-4 file:rounded-md file:border-0 file:text-sm file:font-semibold file:bg-indigo-600 file:text-white hover:file:bg-indigo-700"/>
                                    {fileName && <p className="mt-2 text-xs text-gray-400">Loaded: <span className="font-medium text-gray-300">{fileName}</span></p>}
                                </div>

                                {fileHeaders.length > 0 && (
                                    <>
                                        <div>
                                            <label htmlFor="problem-type" className="block text-sm font-medium text-gray-300">Problem Type</label>
                                            <select id="problem-type" value={problemType} onChange={(e) => setProblemType(e.target.value as 'classification' | 'regression')} className="mt-1 block w-full bg-gray-800 border border-gray-600 rounded-md shadow-sm py-2 px-3 focus:outline-none focus:ring-indigo-500 focus:border-indigo-500 sm:text-sm">
                                                <option value="classification">Classification</option>
                                                <option value="regression">Regression</option>
                                            </select>
                                        </div>
                                        <div>
                                            <label htmlFor="target-column" className="block text-sm font-medium text-gray-300">Target Column</label>
                                            <select id="target-column" value={targetColumn} onChange={(e) => setTargetColumn(e.target.value)} className="mt-1 block w-full bg-gray-800 border border-gray-600 rounded-md shadow-sm py-2 px-3 focus:outline-none focus:ring-indigo-500 focus:border-indigo-500 sm:text-sm">
                                                <option value="" disabled>Select a column</option>
                                                {fileHeaders.map(h => <option key={h} value={h}>{h}</option>)}
                                            </select>
                                        </div>
                                        <button onClick={handleAnalyzeClick} disabled={!targetColumn} className="w-full inline-flex justify-center items-center px-4 py-2 border border-transparent text-sm font-medium rounded-md shadow-sm text-white bg-green-600 hover:bg-green-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-green-500 disabled:bg-gray-500">
                                            {isConfigured ? 'Configuration Set!' : 'Set Configuration'}
                                        </button>
                                    </>
                                )}
                            </div>
                        </div>
                         <div>
                            <h4 className="text-lg font-semibold mb-2 text-indigo-300">Option B: Find a Dataset</h4>
                            <div className="p-4 bg-gray-700/50 rounded-lg">
                                 <p className="mb-4 text-sm">Find publicly available credit datasets. Use the Gemini button for AI-powered suggestions.</p>
                                <button onClick={handleSuggestDatasets} disabled={isLoading} className="mb-4 w-full inline-flex items-center justify-center px-4 py-2 border border-transparent text-sm font-medium rounded-md shadow-sm text-white bg-indigo-600 hover:bg-indigo-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-indigo-500 disabled:bg-indigo-400">
                                    <WandIcon className="w-5 h-5 mr-2"/>
                                    {isLoading ? 'Thinking...' : 'Suggest Datasets with Gemini'}
                                </button>
                                {error && <p className="text-red-400 bg-red-900/50 p-3 rounded-md text-sm">{error}</p>}
                                {datasets.length > 0 && (
                                    <div className="space-y-2 max-h-48 overflow-y-auto">
                                        {datasets.map((ds, index) => (
                                            <div key={index} className="p-2 bg-gray-700 rounded-lg">
                                                <h4 className="font-semibold text-indigo-300 text-sm">{ds.name}</h4>
                                                <a href={ds.url} target="_blank" rel="noopener noreferrer" className="text-xs text-blue-400 hover:underline">View Dataset</a>
                                            </div>
                                        ))}
                                    </div>
                                )}
                            </div>
                        </div>
                    </div>
                    <div className={"mt-4 text-center p-3 rounded-md text-sm " + (isConfigured ? "bg-green-900/50 text-green-300" : "bg-yellow-900/50 text-yellow-300")}>
                        {isConfigured ? "Configuration set! You can now run the pipeline steps below." : "Please upload a dataset and set the configuration to tailor the pipeline."}
                    </div>
                </>
            )
        },
        { title: "Data Cleaning & Preprocessing", content: <>{renderInteractiveBlock('step2', null)}</> },
        {
            title: "Split Dataset",
            content: (
                <>
                    <p className="mb-4">Divide the data into training, validation, and test sets. This is crucial for unbiased model evaluation.</p>
                    <div className="space-y-4 mb-4">
                        <div>
                            <label htmlFor="trainSplit" className="block text-sm font-medium text-gray-300">Training set: {trainSplit}%</label>
                            <input type="range" id="trainSplit" min="1" max="98" value={trainSplit} onChange={handleTrainSplitChange} className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer" />
                        </div>
                        <div>
                            <label htmlFor="validationSplit" className="block text-sm font-medium text-gray-300">Validation set: {validationSplit}%</label>
                            <input type="range" id="validationSplit" min="1" max="98" value={validationSplit} onChange={handleValidationSplitChange} className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer" />
                        </div>
                        <div className="p-3 bg-gray-700 rounded-md text-center font-medium">
                            Test set: <span className="text-indigo-400">{testSplit}%</span>
                        </div>
                    </div>
                    {renderInteractiveBlock('step3', 'step2')}
                </>
            )
        },
        { title: "Evaluate Baseline Models", content: <>{renderInteractiveBlock('step4', 'step3')}</> },
        {
            title: "Hyperparameter Tuning",
            content: (
                 <>
                    <p className="mb-4">Optimize the best-performing model's hyperparameters using a systematic search to improve its predictive power.</p>
                     <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-4">
                        <div>
                            <label htmlFor="nEstimators" className="block text-sm font-medium text-gray-300">n_estimators (Number of Trees/Estimators)</label>
                            <input type="number" id="nEstimators" value={nEstimators} step="10" onChange={(e) => setNEstimators(parseInt(e.target.value, 10))} className="w-full bg-gray-700 border-gray-600 rounded-md text-white p-2" />
                        </div>
                        <div>
                            <label htmlFor="maxDepth" className="block text-sm font-medium text-gray-300">max_depth (Tree Depth)</label>
                            <input type="number" id="maxDepth" value={maxDepth} onChange={(e) => setMaxDepth(parseInt(e.target.value, 10))} className="w-full bg-gray-700 border-gray-600 rounded-md text-white p-2" />
                        </div>
                    </div>
                    {renderInteractiveBlock('step5', 'step4')}
                </>
            )
        },
        { title: "Train & Save Final Model", content: <>{renderInteractiveBlock('step6', 'step5')}</> },
        { title: "Run Predictions & Calculate Metrics", content: <>{renderInteractiveBlock('step7', 'step6')}</> },
        {
            title: "Perform Stress Testing",
            content: (
                 <>
                    <p className="mb-4">Introduce noise to the test data to assess the model's robustness and stability under imperfect conditions.</p>
                    <div className="mb-4">
                        <label htmlFor="noiseLevel" className="block text-sm font-medium text-gray-300">Random Noise Level: {noiseLevel}%</label>
                        <input type="range" id="noiseLevel" min="1" max="50" value={noiseLevel} onChange={(e) => setNoiseLevel(parseInt(e.target.value, 10))} className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer" />
                    </div>
                    {renderInteractiveBlock('step8', 'step7')}
                </>
            )
        },
        {
            title: "Document Results & Visualize",
            content: (
                <>
                    <p className="mb-4">Visualize model performance to provide an intuitive understanding of its effectiveness. Run this step to generate a plot from your data.</p>
                    <div className="h-80 w-full p-4 bg-gray-800 rounded-lg flex items-center justify-center">
                        {plotImages['step9'] ? (
                            <img src={plotImages['step9']} alt="Generated plot" className="w-full h-full object-contain" />
                        ) : (
                            <div className="text-center text-gray-400">
                                <p>Plot will be generated here after running the step.</p>
                                <p className="text-sm">(Placeholder chart below is interactive)</p>
                                <div className="h-48 w-full opacity-30 mt-2">
                                    {problemType === 'classification' ? (
                                        <RocCurveChart data={rocData} auc={simulatedAuc} />
                                    ) : (
                                        <RegressionPlot data={regressionData} r2={simulatedR2} />
                                    )}
                                </div>
                            </div>
                        )}
                    </div>
                    {renderInteractiveBlock('step9', 'step7')}
                </>
            )
        },
        { title: "Set Up Flask API for Inference", content: <>{renderInteractiveBlock('step10', 'step6')}</> },
        { title: "Test API with Sample Inputs", content: <>{renderInteractiveBlock('step11', 'step10', { language: 'bash' })}</> },
        { title: "Simulate Pilot Runs & Log", content: <>{renderInteractiveBlock('step12', 'step10')}</> },
    ], [
        isConfigured, fileName, fileHeaders, targetColumn, problemType,
        trainSplit, validationSplit, testSplit, nEstimators, maxDepth, noiseLevel,
        simulatedAuc, simulatedR2, rocData, regressionData, datasets, isLoading, error,
        isPyodideReady, handleFileChange, handleAnalyzeClick, handleSuggestDatasets, handleTrainSplitChange, handleValidationSplitChange,
        codeSnippets, stepOutputs, executionProgress, runningSteps, debuggingSteps, getStepCode, plotImages, stepErrors
    ]);

    if (!isPyodideReady) {
        return (
            <div className="flex items-center justify-center min-h-screen bg-gray-900 text-white">
                <div className="text-center">
                    <SpinnerIcon className="animate-spin h-10 w-10 text-indigo-400 mx-auto mb-4" />
                    <h2 className="text-2xl font-bold mb-2">Setting up Python Environment</h2>
                    <p className="text-gray-400">{pyodideMessage}</p>
                </div>
            </div>
        );
    }

    return (
        <div className="min-h-screen bg-gray-900 text-gray-200 font-sans">
            <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
                <div className="text-center mb-12">
                    <h1 className="text-4xl font-extrabold text-white sm:text-5xl md:text-6xl">
                        Interactive ML Pipeline
                    </h1>
                    <p className="mt-3 max-w-md mx-auto text-base text-gray-400 sm:text-lg md:mt-5 md:text-xl md:max-w-3xl">
                        A live, in-browser Python environment for your end-to-end machine learning workflow.
                    </p>
                </div>
                
                <div className="space-y-8">
                    {steps.map((step, index) => (
                        <StepCard key={index} stepNumber={index + 1} title={step.title}>
                           {step.content}
                        </StepCard>
                    ))}
                </div>
            </main>
        </div>
    );
};

export default App;
