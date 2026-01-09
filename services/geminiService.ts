// FIX: Import GenerateContentResponse to correctly type the API response.
import { GoogleGenAI, Type, GenerateContentResponse } from "@google/genai";
import type { Dataset } from '../types';

const ai = new GoogleGenAI({ apiKey: process.env.API_KEY as string });

/**
 * A helper function to retry an async operation with exponential backoff.
 * @param apiCall The async function to retry.
 * @param maxRetries The maximum number of retries.
 * @returns The result of the successful apiCall.
 */
const withRetry = async <T>(apiCall: () => Promise<T>, maxRetries: number = 3): Promise<T> => {
    for (let attempt = 0; attempt < maxRetries; attempt++) {
        try {
            return await apiCall();
        } catch (error) {
            if (attempt === maxRetries - 1) {
                console.error(`API call failed after ${maxRetries} attempts.`, error);
                throw error;
            }
            const delay = Math.pow(2, attempt) * 200; // Exponential backoff: 200ms, 400ms, 800ms
            console.warn(`API call failed. Retrying in ${delay}ms... (Attempt ${attempt + 1}/${maxRetries})`);
            await new Promise(resolve => setTimeout(resolve, delay));
        }
    }
    // This line should not be reachable if maxRetries > 0, but is a fallback.
    throw new Error("API call failed after multiple retries.");
};


export const suggestCreditDatasets = async (): Promise<Dataset[]> => {
    const prompt = `
        Suggest 5 publicly available credit scoring or loan default prediction datasets from sources like Kaggle or UCI.
        For each dataset, provide a name, a brief one-sentence description, and the direct URL to the dataset page.
    `;

    try {
        const apiCall = () => ai.models.generateContent({
            model: "gemini-2.5-flash",
            contents: prompt,
            config: {
                responseMimeType: "application/json",
                responseSchema: {
                    type: Type.OBJECT,
                    properties: {
                        datasets: {
                            type: Type.ARRAY,
                            items: {
                                type: Type.OBJECT,
                                properties: {
                                    name: {
                                        type: Type.STRING,
                                        description: 'The name of the dataset.'
                                    },
                                    description: {
                                        type: Type.STRING,
                                        description: 'A brief one-sentence description.'
                                    },
                                    url: {
                                        type: Type.STRING,
                                        description: 'The direct URL to the dataset.'
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
        
        // FIX: Explicitly type the response to resolve 'unknown' type error.
        const response: GenerateContentResponse = await withRetry(apiCall);
        const jsonString = response.text;
        const result = JSON.parse(jsonString);
        return result.datasets || [];

    } catch (error) {
        console.error("Error calling Gemini API:", error);
        throw new Error("Failed to fetch suggestions from Gemini API.");
    }
};


export const debugPythonCode = async (code: string, error: string): Promise<string> => {
    const prompt = `
You are an expert Python programmer specializing in data science with pandas and scikit-learn.
I have a Python script that failed to execute within a Pyodide (WebAssembly) environment.
Your task is to analyze the script and the error message, identify the bug, and provide a corrected version of the complete script.

Constraints:
- ONLY output the complete, corrected Python code.
- Do not include any explanations, apologies, or markdown formatting like \`\`\`python ... \`\`\`.
- Ensure the code is compatible with the Pyodide environment.
- The corrected code should be a drop-in replacement for the original script.

Here is the original Python code that produced the error:
---
${code}
---

Here is the error message that was generated:
---
${error}
---

Corrected Python code:
`;

    try {
        const apiCall = () => ai.models.generateContent({
            model: "gemini-2.5-pro",
            contents: prompt,
        });
        
        // FIX: Explicitly type the response to resolve 'unknown' type error.
        const response: GenerateContentResponse = await withRetry(apiCall);
        const fixedCode = response.text.trim();
        
        // Sometimes the model might still add markdown, let's strip it just in case.
        const strippedCode = fixedCode.replace(/^```python\n/, '').replace(/\n```$/, '');
        
        return strippedCode;

    } catch (e) {
        console.error("Error calling Gemini API for debugging:", e);
        throw new Error("Failed to get debugging suggestions from Gemini API.");
    }
};