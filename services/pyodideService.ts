declare global {
    interface Window {
        loadPyodide: (config: any) => Promise<any>;
        pyodide: any;
    }
}

let pyodide: any;
let pyodideReady = false;

let stdoutBuffer: string[] = [];
let stderrBuffer: string[] = [];

export async function initPyodide(onMessage: (msg: string) => void) {
    if (pyodideReady) return;

    onMessage("Initializing Pyodide runtime...");
    window.pyodide = await window.loadPyodide({
        indexURL: "https://cdn.jsdelivr.net/pyodide/v0.25.1/full/",
    });
    pyodide = window.pyodide;
    
    // Set up stdout/stderr redirection
    pyodide.setStdout({ batched: (str: string) => stdoutBuffer.push(str) });
    pyodide.setStderr({ batched: (str: string) => stderrBuffer.push(str) });

    onMessage("Loading Python packages (pandas, scikit-learn, matplotlib)...");
    await pyodide.loadPackage(["pandas", "scikit-learn", "matplotlib"]);
    
    onMessage("Python environment ready!");
    pyodideReady = true;
}

export async function runPython(code: string): Promise<string> {
    if (!pyodideReady) {
        throw new Error("Pyodide is not ready.");
    }
    // Clear buffers before execution
    stdoutBuffer = [];
    stderrBuffer = [];

    try {
        // Expose a global 'model' variable to persist between runs
        await pyodide.runPythonAsync(code);
        const stdout = stdoutBuffer.join('\n');
        const stderr = stderrBuffer.join('\n');
        if (stderr) {
            return `${stdout}\n${stderr}`;
        }
        return stdout;
    } catch (e: any) {
        const stderr = stderrBuffer.join('\n');
        const errorMessage = `Python Error:\n${e.message}${stderr ? `\n\n${stderr}` : ''}`;
        throw new Error(errorMessage);
    }
}

export function writeFile(filename: string, content: string | ArrayBuffer) {
    if (!pyodideReady) {
        throw new Error("Pyodide is not ready.");
    }
    pyodide.FS.writeFile(filename, content);
}