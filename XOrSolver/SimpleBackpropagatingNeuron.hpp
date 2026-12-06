#pragma once

#include <iostream>
#define _USE_MATH_DEFINES
#include <math.h>
#include <stdexcept>
#include <stdlib.h>
#include <string>
#include "Matrix.hpp"

/// <summary>
/// A very simple neuron with just one input and one output, but with proper backpropagation.
/// </summary>
struct SimpleBackpropagatingNeuron
{
private:
	/// <summary>
	/// The weight of the input.
	/// </summary>
	float weight;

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
	/// Creates a SimpleBackpropagatingNeuron by the given values.
	/// </summary>
	/// <param name="learningRate">The learning rate of the backpropagation algorithm.</param>
	SimpleBackpropagatingNeuron(float learningRate)
	{
		this->weight = randE();
		this->bias = 0.f;

		this->learningRate = learningRate;
	}

	/// <summary>
	/// Deconstructs this SimpleBackpropagatingNeuron.
	/// </summary>
	inline ~SimpleBackpropagatingNeuron() {}

	/// <summary>
	/// Forward-propagates the network.
	/// </summary>
	/// <param name="input">The input of the network.</param>
	/// <returns>The computed output.</returns>
	inline float forward(const float input) const { return weight * input + bias; }

	/// <summary>
	/// Calculates the loss function for all of the inputs in the dataset.
	/// </summary>
	/// <param name="dataset">The set of input and expected output values in a matrix.</param>
	/// <returns>The value of the total loss.</returns>
	/// <exception cref="std::length_error">The X size of the dataset must be 2.</exception>
	float totalLoss(const Matrix<float>& dataset) const
	{
		if (dataset.getLengthX() == 2ull)
			throw std::length_error(lineinfo + " The X size of the '" + nameof(dataset) + "' (" + std::to_string(dataset.getLengthX()) + ") must be 2!");

		float result = 0.f;

		for (size_t i = 0ull; i < dataset.getLengthY(); ++i)
			result += loss(dataset.at(1, i), forward(dataset.at(0ull, i)));

		return result / dataset.getLengthY();
	}

	/// <summary>
	/// Back-propagates the network.
	/// </summary>
	/// <param name="dataset">The set of input and expected output values in a matrix.</param>
	/// <returns>The new total loss.</returns>
	/// <exception cref="std::length_error">The X size of the dataset must be 2.</exception>
	float backward(const Matrix<float>& dataset)
	{
		if (dataset.getLengthX() != 2ull)
			throw std::length_error(lineinfo + " The X size of the '" + nameof(dataset) + "' (" + std::to_string(dataset.getLengthX()) + ") must be 2!");

		float weightChange = 0.f;
		float biasChange = 0.f;

		for (size_t i = 0ull; i < dataset.getLengthY(); ++i)
		{
			const float x1 = dataset.at(0ull, i);
			const float y = dataset.at(1ull, i);

			const float temp = lossDerivative(y, forward(x1));

			weightChange += temp * x1;
			biasChange += temp;
		}

		this->weight -= (weightChange / dataset.getLengthY()) * learningRate;
		this->bias -= (biasChange / dataset.getLengthY()) * learningRate;

		return totalLoss(dataset);
	}

	/// <summary>
	/// Builds a network and trains it on the given dataset.
	/// </summary>
	/// <param name="learningRate">The learning rate of the backpropagation.</param>
	/// <param name="dataset">The set of input and expected output values in a matrix.</param>
	/// <exception cref="std::length_error">The X size of the dataset must be 2.</exception>
	static void run(float learningRate, const Matrix<float>& dataset)
	{
		SimpleBackpropagatingNeuron n(learningRate);

		std::cout << "Initial weight: " << n.weight << std::endl
			<< "Initial bias: " << n.bias << std::endl << std::endl;

		float loss = 1.f;
		for (size_t i = 0ull; i < 1e+4 && loss > 1e-6; ++i)
		{
			loss = n.backward(dataset);

			//std::cout << "Current loss: " << loss << "  Current weight: " << n.weight << "  Current bias: " << n.bias << std::endl;
		}

		std::cout << "----------------------------" << std::endl << "Final loss: " << n.totalLoss(dataset) << std::endl;

		for (size_t i = 0ull; i < dataset.getLengthY(); ++i)
			std::cout << dataset.at(0ull, i) << " - " << dataset.at(1ull, i) << " : " << n.forward(dataset.at(0ull, i)) << std::endl;

		std::cout << std::endl << "Final weight: " << n.weight << std::endl
			<< "Final bias: " << n.bias << std::endl << std::endl;
	}
};