#include <iostream>
#include "SimpleNeuron.hpp"
#include "ComplexNeuron.hpp"
#include "SimpleBackpropagatingNeuron.hpp"
#include "ComplexBackpropagatingNeuron.hpp"
#include "NeuralNetwork.hpp"

Matrix<float> twiceStates = Matrix<float>(2ull, 5ull).make(
	0.f, 0.f,
	1.f, 2.f,
	2.f, 4.f,
	3.f, 6.f,
	4.f, 8.f
);

Matrix<float> twicePlusOneStates = Matrix<float>(2ull, 5ull).make(
	0.f, 1.f,
	1.f, 3.f,
	2.f, 5.f,
	3.f, 7.f,
	4.f, 9.f
);

Matrix<float> orStates = Matrix<float>(3ull, 4ull).make(
	0.f, 0.f, 0.f,
	1.f, 0.f, 1.f,
	0.f, 1.f, 1.f,
	1.f, 1.f, 1.f
);

Matrix<float> andStates = Matrix<float>(3ull, 4ull).make(
	0.f, 0.f, 0.f,
	1.f, 0.f, 0.f,
	0.f, 1.f, 0.f,
	1.f, 1.f, 1.f
);

Matrix<float> norStates = Matrix<float>(3ull, 4ull).make(
	0.f, 0.f, 1.f,
	1.f, 0.f, 0.f,
	0.f, 1.f, 0.f,
	1.f, 1.f, 0.f
);

Matrix<float> nandStates = Matrix<float>(3ull, 4ull).make(
	0.f, 0.f, 1.f,
	1.f, 0.f, 1.f,
	0.f, 1.f, 1.f,
	1.f, 1.f, 0.f
);

Matrix<float> xorStates = Matrix<float>(3ull, 4ull).make(
	0.f, 0.f, 0.f,
	1.f, 0.f, 1.f,
	0.f, 1.f, 1.f,
	1.f, 1.f, 0.f
);

Matrix<Vector<float>> addStates = Matrix<Vector<float>>(2ull, 4ull).make(
	Vector<float>(2ull).make(0.f, 0.f), Vector<float>(2ull).make(0.f, 0.f),
	Vector<float>(2ull).make(1.f, 0.f), Vector<float>(2ull).make(0.f, 1.f),
	Vector<float>(2ull).make(0.f, 1.f), Vector<float>(2ull).make(0.f, 1.f),
	Vector<float>(2ull).make(1.f, 1.f), Vector<float>(2ull).make(1.f, 0.f)
);

int main()
{
	srand(static_cast<unsigned int>(time(0ull)));

	try
	{
		// SimpleNeuron::run(twicePlusOneStates, 1e-5f, 1e+2f);
		// ComplexNeuron::run(orStates, 1e-2f, 1e+2f);
		// SimpleBackpropagatingNeuron::run(twiceStates, 1e-1f);
		// ComplexBackpropagatingNeuron::run(orStates, 1e+1f);

		/*{
			Matrix<float> dataset = Matrix<float>(xorStates);
			Matrix<Vector<float>> datasetMV = Matrix<Vector<float>>(2, dataset.getLengthY());
			for (size_t y = 0; y < dataset.getLengthY(); ++y)
			{
				datasetMV.put(0, y, Vector<float>(2).put(0, dataset.at(0, y)).put(1, dataset.at(1, y)));
				datasetMV.put(1, y, Vector<float>(1).put(0, dataset.at(2, y)));
			}

			NeuralNetwork::run({2, 2, 1}, datasetMV, 1e+1f);
		}*/

		NeuralNetwork::run({ 2ull, 2ull, 2ull }, addStates, 1e+1f);
	}
	catch (const std::exception& e)
	{
		std::cerr << e.what() << std::endl;
	}

	return 0;
}