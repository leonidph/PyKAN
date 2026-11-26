#include "complex_kan.h"
#include <iostream>
#include <iomanip>
#include "task.h"

using namespace ckan;

static Cx make_grid(int n, double lo, double hi) {
    auto x1 = torch::linspace(lo, hi, n);
    auto y1 = torch::linspace(lo, hi, n);
    auto grids = torch::meshgrid({x1, y1}, "ij");
    return {grids[0].reshape({-1, 1}), grids[1].reshape({-1, 1})};
}

static Cx target_exp1(const Cx& z)
{
/*    auto ex = torch::exp(z.re);
    return {ex * torch::cos(z.im) , ex * torch::sin(z.im)};*/

/*    return pow(z,3); */
/*    return pow(z,3) + (double)10.0; */
    return sin(z);
}
static Cx target_exp2(const Cx& z)
{
  return pow(z,3) + (double)10.0;

}
static Cx target_exp3(const Cx& z)
{
    return pow(z,3);
}


static Cx target_conjugate(const Cx& z) {
    return {z.re, -z.im};
}

template <typename Model>
static float train(Model& model, const Cx& input, const Cx& target,
                   int epochs, double lr, double cr_weight = 0.0)
{
    torch::optim::Adam optimizer(model->parameters(), torch::optim::AdamOptions(lr));

    for (int epoch = 0; epoch < epochs; ++epoch)
    {
        optimizer.zero_grad();
        auto pred = model->forward(input);
        torch::Tensor loss = mse_complex(pred, target);
        if (cr_weight > 0.0)
        {
            loss = loss + cr_weight * cr_penalty(model, input.re, input.im);
        }
        loss.backward();
        optimizer.step();
        if (epoch % 250 == 0 || epoch == epochs - 1)
        {

            std::cout << "epoch " << epoch << "\t\t loss=" << loss.item<float>() << "\n";
        }
    }
    torch::Tensor result = mse_complex(model->forward(input), target);
    return result.item<float>();
}
/*
int main() {
    torch::manual_seed(7);
    torch::set_num_threads(4);


    std::cout << "\n[1] Holomorphic polynomial KAN: approximate exp(z)\n";
    auto cmInput = make_grid(1000, -0.8, 0.8);
    auto cmExpectation = target_exp(cmInput);

    HolomorphicKAN holomorphic(1, 1, 20);
    float errA = train(holomorphic, cmInput,cmExpectation , 5000, 0.021);
    std::cout << "Holomorphic KAN MSE: " << std::setprecision(8) << errA << "\n";
    TORCH_CHECK(std::isfinite(errA) && errA < 2e-3, "Holomorphic exp approximation failed");

//    std::cout << "\n[2] General spline KAN: approximate conjugation (non-holomorphic)\n";

//    ComplexSplineKAN spline(1, 1, 10, -1.2, 1.2, -1.2, 1.2);
//    float errB =train(spline, cmInput,cmExpectation , 2500, 0.021);
//    std::cout << "Spline KAN conjugate MSE: " << errB << "\n";
//    TORCH_CHECK(std::isfinite(errB) && errB < 2e-2, "Spline conjugation approximation failed");


//    std::cout << "\n[3] CR penalty sanity check\n";
//    auto zC = make_grid(1000, -0.6, 0.6);
//    auto cr_model = HolomorphicKAN(1, 1, 5);
//    auto cr = cr_penalty(cr_model, zC.re, zC.im).item<double>();
//    std::cout << "Polynomial model finite-difference CR penalty: " << cr << "\n";
//    TORCH_CHECK(std::isfinite(cr), "CR penalty is not finite");

    std::cout << "\nAll tests completed.\n";
    return 0;
}*/


nlohmann::json ComplexKan(nlohmann::json params)
{
    torch::manual_seed(1);
    torch::Device device( torch::kCPU);

    HolomorphicKAN holomorphic(1, 1, 20);

    torch::Tensor tInput = params["X"];
    Cx  cmInput;
    cmInput.createFromTensor(tInput);


    Cx cmExpectation;
    cmExpectation.createFromTensor(params["Y"]);



    float errA = train(holomorphic, cmInput,cmExpectation , 1000, 0.021);
    torch::save(holomorphic, "holomorphic.pt");
    std::string explanation=" HolomorphicKAN finished , last error  - " + std::to_string(errA) + " data set - "+ params["data_set"].get<std::string>();
            /* "layers-" + std::to_string(params["layers"].get<int>() )+
                    " InternalSize - " + std::to_string(params["intSize"].get<int>())  +
            " Real Epochs - " +std::to_string(epoch) ;*/

    torch::save(holomorphic,params["save_name"]);

    params["explanation"] =explanation;
    params["loss_result"] =errA;

    return params;
}




void ComplexKanExecute(TaskExecutor &executor)
{
    nlohmann::json prm;
    std::set<uint64_t> tasksID;

    auto cmInput = make_grid(4000, -0.8, 0.8);
    auto cmExpectation1 = target_exp1(cmInput);
    auto cmExpectation2 = target_exp2(cmInput);
    auto cmExpectation3 = target_exp3(cmInput);
    std::vector<Cx> expRes={cmExpectation1,cmExpectation2,cmExpectation3};

    for(int i=0;i<3;i++)
    {
       prm["X"] = cmInput.tensor();
       prm["Y"] = expRes[i].tensor();
       prm["save_name"] = std::string("cm_kan")+ std::to_string(i+1)+".pt";
       prm["data_set"] = std::string("set ")+ std::to_string(i+1);
       tasksID.insert(executor.PushTask("CXKAN",prm));
    }
    // KAN data set
/*    auto X = torch::linspace(-2,3,1000).view({-1,1});
    auto Y = torch::sin(3*X);

    //      KAN
    std::vector<size_t> layers={3};
    std::vector<size_t> internalsizes={8};//{8,16,32,64,128,256};
    std::vector<size_t> knots={10};

    for(auto ls:layers)
        for(auto is:internalsizes)
            for(auto kn:knots)
            {
                prm["in"]=1;
                prm["out"]=1;
                prm["layers"]=ls;
                prm["intSize"] =is;
                prm["knots"] = kn;
                prm["maxEpoch"]=4000;
                nlohmann::json jX = X;
                prm["X"] =jX;
                prm["Y"] = Y;
                tasksID.insert(executor.PushTask("CXKAN",prm));
            }

*/


    std::this_thread::sleep_for(std::chrono::seconds(2));
    while(executor.hasJobs())
    {
        for(uint64_t id:tasksID)
        {
            nlohmann::json res;
            if(executor.getTaskResult(id,res))
            {
                std::cout << "Task "<< id <<"  result - "<<res["loss_result"].get<float>()<< " expl-"<<res["explanation"]<<" Time-"<<res["time"].get<int>()<<" sec"<<std::endl;
                tasksID.erase(id);
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    std::cout << " ************************************************ "<<std::endl;
    for(uint64_t id:tasksID)
    {
        nlohmann::json res;
        executor.getTaskResult(id,res);
        std::cout << "Task "<< id <<"  result - "<<res["loss_result"].get<float>()<< " expl-"<<res["explanation"]<<" Time-"<<res["time"].get<int>()<<" sec"<<std::endl;
    }

}
