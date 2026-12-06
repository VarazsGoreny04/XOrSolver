#pragma once

#include <iostream>
#define _USE_MATH_DEFINES
#include <math.h>
#include <stdexcept>
#include <stdlib.h>
#include <string>
#include "Matrix.hpp"

/// <summary>
/// A neuron with two inputs and one output, but with proper backpropagation.
/// </summary>
struct ComplexBackpropagatingNeuron
{
private:
	/// <summary>
	/// The weight of the first input.
	/// </summary>
	float weight1;

	/// <summary>
	/// The weight of the second input.
	/// </summary>
	float weight2;

	/// <summary>
	/// The bias of this neuron.
	/// </summary>
	float bias;

	/// <summary>
	/// The learning rate of the backpropagation algorithm.
	/// </summary>
	float learningRate;

	/// <summary>
	/// Creates a random value between -e and e.
	/// </summary>
	/// <returns>The created value.</returns>
	static float randE()
	{
		const double random = 2.f * ((double)rand() / RAND_MAX) - 1.f;
		const double cubedRandom = random * random * random;

		return (float)(cubedRandom * M_E);
	}

	/// <summary>
	/// The activation function of the backpropagation.
	/// </summary>
	/// <param name="x">The input value.</param>
	/// <returns>The crated value.</returns>
	static inline float activation(const float x) { return 1.f / (1.f + expf(-x)); }

	/// <summary>
	/// The the derivative of the activation function of the backpropagation.
	/// </summary>
	/// <param name="x">The input value.</param>
	/// <returns>The crated value.</returns>
	static inline float activationDerivative(const float x)
	{
		const float temp = activation(x);

		return temp * (1.f - temp);
	}

	/// <summary>
	/// The loss/cost function.
	/// </summary>
	/// <param name="expected">The expected value.</param>
	/// <param name="predicted">The predicted value.</param>
	/// <returns>The squared difference between the expected and predicted values.</returns>
	static inline float loss(const float expected, const float predicted)
	{
		const float loss = predicted - expected;

		return loss * loss;
	}

	/// <summary>
	/// The derivative of the loss/cost function.
	/// </summary>
	/// <param name="expected">The expected value.</param>
	/// <param name="predicted">The predicted value.</param>
	/// <returns>The derivative of the squared difference between the expected and predicted values.</returns>
	static inline float lossDerivative(const float expected, const float predicted)
	{
		const float loss = predicted - expected;

		return 2.f * loss;
	}

public:
	/// <summary>
	/// Creates a ComplexBackpropagatingNeuron by the given values.
	/// </summary>
	/// <param name="learningRate">The learning rate of the backpropagation algorithm.</param>
	ComplexBackpropagatingNeuron(float learningRate)
	{
		this->weight1 = randE();
		this->weight2 = randE();
		this->bias = 0.f;

		this->learningRate = learningRate;
	}

	/// <summary>
	/// Deconstructs this ComplexBackpropagatingNeuron.
	/// </summary>
	inline ~ComplexBackpropagatingNeuron() {}

	/// <summary>
	/// Forward-propagates the network.
	/// </summary>
	/// <param name="input1">The first input of the network.</param>
	/// <param name="input2">The second input of the network.</param>
	/// <returns>The computed output.</returns>
	inline float forward(const float input1, const float input2) const { return activation(weight1 * input1 + weight2 * input2 + bias); }

	/// <summary>
	/// Calculates the loss function for all of the inputs in the dataset.
	/// </summary>
	/// <param name="dataset">The set of input and expected output values in a matrix.</param>
	/// <returns>The value of the total loss.</returns>
	/// <exception cref="std::length_error">The X size of the dataset must be 3.</exception>
	float totalLoss(const Matrix<float>& dataset) const
	{
		if (dataset.getLengthX() != 3ull)
			throw std::length_error(lineinfo + " The X size of the '" + nameof(dataset) + "' (" + std::to_string(dataset.getLengthX()) + ") must be 3!");

		float result = 0.f;

		for (size_t i = 0ull; i < dataset.getLengthY(); ++i)
			result += loss(dataset.at(2ull, i), forward(dataset.at(0ull, i), dataset.at(1ull, i)));

		return result / dataset.getLengthY();
	}

	/// <summary>
	/// Back-propagates the network.
	/// </summary>
	/// <param name="dataset">The set of input and expected output values in a matrix.</param>
	/// <returns>The new total loss.</returns>
	/// <exception cref="std::length_error">The X size of the dataset must be 3.</exception>
	float backward(const Matrix<float>& dataset)
	{
		if (dataset.getLengthX() != 3ull)
			throw std::length_error(lineinfo + " The X size of the '" + nameof(dataset) + "' (" + std::to_string(dataset.getLengthX()) + ") must be 3!");

		float weightChange1 = 0.f;
		float weightChange2 = 0.f;
		float biasChange = 0.f;

		for (size_t i = 0ull; i < dataset.getLengthY(); ++i)
		{
			const float x1 = dataset.at(0ull, i);
			const float x2 = dataset.at(1ull, i);
			const float y = dataset.at(2ull, i);

			const float ad = activationDerivative(forward(x1, x2));
			const float ld = lossDerivative(y, forward(x1, x2));
			const float ldXAd = ld * ad;

			weightChange1 += ldXAd * x1;
			weightChange2 += ldXAd * x2;
			biasChange += ldXAd;
		}

		this->weight1 -= (weightChange1 / dataset.getLengthY()) * learningRate;
		this->weight2 -= (weightChange2 / dataset.getLengthY()) * learningRate;
		this->bias -= (biasChange / dataset.getLengthY()) * learningRate;

		return totalLoss(dataset);
	}

	/// <summary>
	/// Builds a network and trains it on the given dataset.
	/// </summary>
	/// <param name="learningRate">The learning rate of the backpropagation.</param>
	/// <param name="dataset">The set of input and expected output values in a matrix.</param>
	/// <exception cref="std::length_error">The X size of the dataset must be 3.</exception>
	static void run(float learningRate, const Matrix<float>& dataset)
	{
		ComplexBackpropagatingNeuron n(learningRate);

		std::cout << "Initial weight1: " << n.weight1 << std::endl
			<< "Initial weight1: " << n.weight2 << std::endl
			<< "Initial bias: " << n.bias << std::endl << std::endl;

		float loss = 1.f;
		for (size_t i = 0ull; i < 1e+4 && loss > 1e-6; ++i)
		{
			loss = n.backward(dataset);

			/*std::cout << "Current loss: " << loss <<
				"  Current weight1: " << n.weight1 <<
				"  Current weight2: " << n.weight2 <<
				"  Current bias: " << n.bias << std::endl;*/
		}

		std::cout << "----------------------------" << std::endl << "Final loss: " << n.totalLoss(dataset) << std::endl;

		for (size_t i = 0ull; i < dataset.getLengthY(); ++i)
		{
			std::cout << dataset.at(0ull, i) << " - " << dataset.at(1ull, i) << " - " << dataset.at(2ull, i)
				<< " : " << n.forward(dataset.at(0ull, i), dataset.at(1ull, i)) << std::endl;
		}

		std::cout << std::endl << "Final weight1: " << n.weight1 << std::endl
			<< "Final weight2: " << n.weight2 << std::endl
			<< "Final bias: " << n.bias << std::endl << std::endl;
	}
};