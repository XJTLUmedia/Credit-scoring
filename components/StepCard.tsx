
import React from 'react';

interface StepCardProps {
    stepNumber: number;
    title: string;
    children: React.ReactNode;
}

export const StepCard: React.FC<StepCardProps> = ({ stepNumber, title, children }) => {
    return (
        <div className="bg-gray-800/50 backdrop-blur-sm border border-gray-700 rounded-xl shadow-lg overflow-hidden">
            <div className="p-6">
                <div className="flex items-center mb-4">
                    <span className="flex-shrink-0 w-12 h-12 flex items-center justify-center bg-indigo-600 text-white text-2xl font-bold rounded-full">
                        {stepNumber}
                    </span>
                    <div className="ml-4">
                        <h3 className="text-2xl font-bold text-white">{title}</h3>
                    </div>
                </div>
                <div className="prose prose-invert prose-lg text-gray-300 max-w-none">
                    {children}
                </div>
            </div>
        </div>
    );
};
