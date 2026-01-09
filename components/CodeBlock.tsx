import React, { useState } from 'react';
import { ClipboardIcon } from './icons/ClipboardIcon';
import { CheckIcon } from './icons/CheckIcon';

interface CodeBlockProps {
    language: string;
    code: string;
    editable?: boolean;
    value?: string;
    onChange?: (e: React.ChangeEvent<HTMLTextAreaElement>) => void;
}

export const CodeBlock: React.FC<CodeBlockProps> = ({ language, code, editable, value, onChange }) => {
    const [isCopied, setIsCopied] = useState(false);

    const copyToClipboard = () => {
        const textToCopy = editable ? value || '' : code.trim();
        navigator.clipboard.writeText(textToCopy).then(() => {
            setIsCopied(true);
            setTimeout(() => setIsCopied(false), 2000);
        });
    };
    
    const lines = (editable ? value : code)?.trim().split('\n').length || 1;

    return (
        <div className="bg-gray-900 rounded-lg overflow-hidden my-4 relative border border-gray-700">
            <div className="flex justify-between items-center px-4 py-2 bg-gray-800 border-b border-gray-700">
                <span className="text-xs font-semibold text-gray-400 uppercase">{language}</span>
                <button
                    onClick={copyToClipboard}
                    className="flex items-center px-2 py-1 text-xs font-medium text-gray-300 bg-gray-700 rounded hover:bg-gray-600 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-offset-gray-900 focus:ring-indigo-500"
                >
                    {isCopied ? (
                        <>
                            <CheckIcon className="w-4 h-4 mr-1 text-green-400" />
                            Copied!
                        </>
                    ) : (
                         <>
                            <ClipboardIcon className="w-4 h-4 mr-1" />
                            Copy Code
                        </>
                    )}
                </button>
            </div>
            {editable ? (
                <textarea
                    value={value}
                    onChange={onChange}
                    spellCheck="false"
                    className="p-4 text-sm w-full bg-transparent text-gray-200 font-mono outline-none resize-none block"
                    rows={lines > 0 ? lines : 1}
                    style={{ fontFamily: 'monospace' }}
                />
            ) : (
                <pre className="p-4 text-sm overflow-x-auto">
                    <code className={`language-${language}`}>{code.trim()}</code>
                </pre>
            )}
        </div>
    );
};
