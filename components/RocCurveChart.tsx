
import React from 'react';
import {
    ResponsiveContainer,
    LineChart,
    CartesianGrid,
    XAxis,
    YAxis,
    Tooltip,
    Legend,
    Line,
} from 'recharts';

interface RocCurveChartProps {
    data: { fpr: number, tpr: number }[];
    auc: number;
}

export const RocCurveChart: React.FC<RocCurveChartProps> = ({ data, auc }) => {
    return (
        <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data} margin={{ top: 5, right: 20, left: -10, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#4A5568" />
                <XAxis 
                    dataKey="fpr" 
                    type="number"
                    domain={[0, 1]}
                    label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -5, fill: '#A0AEC0' }}
                    stroke="#A0AEC0"
                />
                <YAxis 
                    domain={[0, 1.05]}
                    label={{ value: 'True Positive Rate', angle: -90, position: 'insideLeft', fill: '#A0AEC0' }}
                    stroke="#A0AEC0"
                />
                <Tooltip
                    contentStyle={{ backgroundColor: '#1A202C', border: '1px solid #4A5568' }}
                    labelStyle={{ color: '#E2E8F0' }}
                />
                <Legend wrapperStyle={{ color: '#E2E8F0' }} />
                <Line 
                    type="monotone" 
                    dataKey="tpr" 
                    stroke="#818CF8"
                    strokeWidth={2}
                    dot={false}
                    name={`Model (AUC = ${auc.toFixed(2)})`}
                />
                <Line 
                    type="linear"
                    dataKey={(d) => d.fpr} 
                    stroke="#718096"
                    strokeWidth={2}
                    dot={false}
                    strokeDasharray="5 5"
                    name="Random Chance"
                />
            </LineChart>
        </ResponsiveContainer>
    );
};
