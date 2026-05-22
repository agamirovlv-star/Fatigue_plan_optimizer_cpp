#ifndef FATIGUE_CURVE_H
#define FATIGUE_CURVE_H

#include <Eigen/Core>
#include <Eigen/Cholesky>
#include <vector>

struct FatigueResult {
    double sigma_inf;
    double C;
    double m;
    double Q;  // среднеквадратичная невязка
    Eigen::MatrixXd covariance;  // ковариационная матрица параметров
    int optimization_status;  // статус оптимизации
    int iterations;  // число итераций
};

// Структура функтора для LM-оптимизации
struct FatigueFunctor {
    int m_inputs;
    int m_values;
    
    std::vector<double> cx;
    std::vector<double> lgN;
    std::vector<double> w;
    int ku;
    
    FatigueFunctor(int ku, const std::vector<double>& cx, 
                   const std::vector<double>& lgN, const std::vector<double>& w);
    
    int operator()(const Eigen::VectorXd &x, Eigen::VectorXd &fvec) const;
    int df(const Eigen::VectorXd &x, Eigen::MatrixXd &fjac) const;
    int inputs() const { return m_inputs; }
    int values() const { return m_values; }
};

// Вычисление весов
std::vector<double> computeWeights(int ku, const std::vector<int>& ni,
                                   const std::vector<double>& lgN,
                                   const std::vector<double>& slgN);

// Вычисление начальных приближений
void computeInitialParameters(int ku, const std::vector<double>& cx,
                              const std::vector<double>& lgN,
                              double sigma_inf_init,
                              double& logC_init, double& m_init);

// Основная функция оценки параметров
FatigueResult estimateFatigueCurve(int ku, const std::vector<double>& cx,
                                   const std::vector<int>& ni,
                                   const std::vector<double>& lgN,
                                   const std::vector<double>& slgN,
                                   double sigma_inf_guess = 120.0);

// Вычисление ковариационной матрицы
Eigen::MatrixXd computeCovarianceMatrix(const FatigueFunctor& functor,
                                         const Eigen::VectorXd& x_final,
                                         double Q, int n_params);

#endif // FATIGUE_CURVE_H